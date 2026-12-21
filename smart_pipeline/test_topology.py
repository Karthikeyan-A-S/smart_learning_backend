import unittest
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from topology import topology
from simulator_export import export, roles, mirrored_symbol
from diodes import hooked_cathode, zener_value
from reconcile import arbitrate
from vision import cut_symbols, ink, prepare, remove_text, resolve_output_ports


def trace(wires, pins=(), bridges=()):
    skeleton = skeletonize(wires > 0).astype(np.uint8)*255
    return topology(skeleton, wires, wires, pins, bridges)


class TopologyTests(unittest.TestCase):
    def test_nearby_passive_values(self):
        from values import match_values
        def box(x,y,w):
            return dict(bbox=[x,y,x+w,y+10],polygon=[[x,y],[x+w,y],[x+w,y+10],[x,y+10]])
        parts=[{"id":i,"class":kind,**box(i*60,0,30)}
               for i,kind in enumerate(["resistor","capacitor","inductor","variable_resistor","resistor"])]
        labels=[dict(text=t,**box(x,13,w)) for t,x,w in
                [("4.7",0,14),("kΩ",16,12),("0.1 HF",60,30),("22 mH",120,30),("10 kΩ",180,30),("R5",240,12)]]
        result=match_values(parts,labels)
        self.assertEqual(set(result),{0,1,2,3})
        for i,value in enumerate([4700,1e-7,.022,10000]):
            self.assertAlmostEqual(result[i]["value"],value,places=12)
        self.assertEqual(result[1]["raw_text"],"0.1 HF")

    def test_grayscale_detection_survives_text_mask_and_retry(self):
        from unittest.mock import patch
        from pipeline import reconcile
        gray = np.full((64,64),255,np.uint8)
        gray[10:50,29:32] = 0
        gray[2:6,2:6] = 0
        mask = np.zeros_like(gray)
        mask[2:6,2:6] = 255
        for label,score in (("ujt",.85),("jfet",.52)):
            c = {"id":"c0","class":label,"model_label":label,"box":(14,9,48,52),"score":score}
            state = dict(gray=gray,clean=np.full_like(gray,255),text_mask=mask,texts=[],detections=[c])
            with patch("pipeline.detect_components",return_value={"detections":[]}) as detect, patch("pipeline.predict_orientation") as pose:
                result = reconcile(state,None,None,{"schema":{}},None)
                self.assertEqual(result["components"][0]["class"],label)
                self.assertEqual(result["clean"][3,3],255)
                self.assertEqual(pose.call_args.args[0].getpixel((3,3)),(0,0,0))
                if score<.65:
                    detect.assert_called_once()
                    self.assertIs(detect.call_args.args[0]["gray"],gray)
                    self.assertEqual(detect.call_args.args[2],1280)
                else:
                    detect.assert_not_called()

    def test_ujt_side_contact_requires_three_distinct_edges(self):
        from vision import side_contact
        box = (10,10,90,90)
        self.assertEqual(side_contact(box,[(80,9),(80,90),(9,20)]),"left")
        self.assertIsNone(side_contact(box,[(80,9),(80,90),(70,90)]))

    def test_zener_and_plain_cathode_in_source_images(self):
        examples = Path(__file__).parent/"examples"
        for path,box,expected in [("forward_bias/image.png",(427,132,462,164),True),
                                  ("pn diode/pn.png",(421,119,452,147),False)]:
            gray = cv2.imread(str(examples/path),cv2.IMREAD_GRAYSCALE)
            for direction in ("down","right","up","left"):
                self.assertEqual(hooked_cathode(gray,box,direction),expected)
                x,y,r,b = box
                box = (y,gray.shape[1]-r,b,gray.shape[1]-x)
                gray = np.rot90(gray)
        self.assertEqual(zener_value("FZ 9.1"),9.1)
        self.assertIsNone(zener_value("1N4001"))

    def test_label_only_detection_and_embedded_marking(self):
        gray = np.full((60,110),255,np.uint8)
        for x in (10,70):
            cv2.putText(gray,"A",(x,33),cv2.FONT_HERSHEY_SIMPLEX,.5,0,1)
        cv2.circle(gray,(75,28),19,0,2)
        mask = np.zeros_like(gray)
        texts = []
        for x in (9,69):
            mask[20:35,x:x+13] = ink(gray)[20:35,x:x+13]
            texts.append(dict(text="A",confidence=.95,polygon=[[x,20],[x+12,20],[x+12,34],[x,34]]))
        comps = [dict(id="false",box=(7,16,24,37)),dict(id="meter",box=(53,6,98,51))]
        retained,labels,final = arbitrate(gray,mask,comps,texts)
        self.assertEqual([c["id"] for c in retained],["meter"])
        self.assertEqual(labels,[texts[0]])
        self.assertEqual(retained[0]["markings"][0]["text"],"A")
        self.assertTrue(final[:,9:22].any())
        self.assertFalse(final[:,69:82].any())

    def test_two_stage_amplifier_transistor_pins(self):
        source = Path(__file__).parent/"examples/two-stage-rc/Two-Stage-R-C-Coupled-Transistor-Amplifier-34.jpg"
        gray = cv2.imread(str(source),cv2.IMREAD_GRAYSCALE)
        for x,y,r,b,lead in [(116,123,158,165,144),(262,124,304,165,290)]:
            comp = dict(id="Q",polygon=[[x,y],[r,y],[r,b],[x,b]],
                        raw_orientation=dict(direction=dict(label="left"),mirror=dict(label="mirrored",score=.87)))
            comp["class"] = "npn"
            pins = [dict(point=(lead,y-1)),dict(point=(lead,b)),dict(point=(x-1,144))]
            self.assertEqual(roles(comp,pins,gray),(["c","e","b"],0))

    def test_adjustable_supply(self):
        c = dict(id="c1", detector_class="rps_adjustable", pins=["top","bottom"],
                 polygon=[[10,10],[40,10],[40,60],[10,60]], supply_range="(2-30)V",
                 raw_orientation=dict(direction=dict(label="up")))
        c["class"] = "voltage"
        result = dict(source="supply.png",components=[c],texts=[],pins=[
            dict(id="top",point=[25,9],group=1,attached=True),
            dict(id="bottom",point=[25,61],group=2,attached=True)])
        circuit, mapping, _ = export(result,np.zeros((80,80,3),np.uint8))
        supply = circuit["parts"][0]
        self.assertEqual((supply["k"],supply["bias"],supply["value"]),("V",2,0))
        self.assertEqual(circuit["dcSource"],"V1")
        self.assertEqual(mapping["c1"]["pins"],{"top":"V1.a","bottom":"V1.b"})

    def test_v3_base_left_mirror_convention(self):
        gray = np.full((50,50),255,np.uint8)
        pins = [dict(point=p) for p in [(30,9),(30,41),(9,25)]]
        for family in ("npn","pnp"):
            for label, expected in [("normal",["e","c","b"]), ("mirrored",["c","e","b"])]:
                comp = {"class":family, "polygon":[[10,10],[40,10],[40,40],[10,40]],
                        "raw_orientation":dict(direction=dict(label="left"),mirror=dict(label=label,score=.9))}
                self.assertEqual(roles(comp,pins,gray), (expected,0))

    def test_output_gap_and_real_switch_blade(self):
        gray = np.full((80,40),255,np.uint8)
        gray[10:32,20] = gray[48:70,20] = 0
        switch = {"id":"s","class":"switch","box":(15,28,26,53),"score":.8}
        ports = [{"id":str(y),"class":"port","box":(18,y-2,23,y+3)} for y in (10,69)]
        label = [{"text":"Vout","polygon":[[16,34],[35,34],[35,44],[16,44]]}]
        self.assertEqual(resolve_output_ports(gray,[switch,*ports],[]),[switch,*ports])
        self.assertEqual(resolve_output_ports(gray,[switch,*ports],label),ports)
        cv2.line(gray,(20,31),(25,44),0,1)
        self.assertIn(switch,resolve_output_ports(gray,[switch,*ports],label))

    def cross(self, dot=False):
        wire = np.zeros((81,81), np.uint8)
        tips = [(4,40),(76,40),(40,4),(40,76)]
        for tip in tips:
            cv2.line(wire, (40,40), tip, 255, 2)
        if dot:
            cv2.circle(wire, (40,40), 7, 255, -1)
        pins = [dict(point=p, id=i, contact_width=3) for i,p in enumerate(tips)]
        return trace(wire, pins)

    def test_t_with_short_dead_spur(self):
        wire=np.zeros((81,81),np.uint8)
        tips=[(5,40),(75,40),(40,5)]
        for tip in tips:
            cv2.line(wire,(40,40),tip,255,3)
        cv2.line(wire,(40,40),(40,45),255,2)
        pins=[dict(id=i,point=p,contact_width=3) for i,p in enumerate(tips)]
        _,groups,xs=trace(wire,pins)
        self.assertTrue(any(len(g["pins"])==3 for g in groups))
        self.assertEqual(xs[0]["decision"],"join")

    def test_short_t_gap_requires_clear_perpendicular_rail(self):
        for distance,opposite,expected in [(3,False,True),(6,False,False),(3,True,False)]:
            wire=np.zeros((81,81),np.uint8)
            cv2.line(wire,(5,40),(75,40),255,1)
            cv2.line(wire,(40,5),(40,40-distance),255,1)
            if opposite:
                cv2.line(wire,(40,43),(40,75),255,1)
            pins=[dict(id=i,point=p,contact_width=1) for i,p in enumerate([(5,40),(75,40),(40,5)])]
            _,groups,xs=trace(wire,pins)
            self.assertEqual(any(len(g["pins"])==3 for g in groups),expected)
            if expected:
                self.assertTrue(xs[0]["uncertain"])

    def test_retracted_skeleton_needs_continuous_ink(self):
        for blank in (False,True):
            wire=np.zeros((50,50),np.uint8)
            wire[5:45,24]=255
            sk=wire.copy()
            sk[5:10]=0
            if blank:
                wire[7,24]=0
            pins=[dict(id=0,point=(24,5),contact_width=3)]
            topology(sk,wire,wire,pins)
            self.assertEqual(pins[0]["attached"],not blank)

    def test_reflections_use_terminal_geometry(self):
        def mirrored(kind,roles,points,angle=0):
            return mirrored_symbol(kind,roles,[dict(point=p) for p in points],angle)
        self.assertTrue(mirrored("SCR",["a","g","k"],[(0,-15),(18,0),(0,15)]))
        self.assertFalse(mirrored("SCR",["a","g","k"],[(0,-15),(-18,0),(0,15)]))
        self.assertTrue(mirrored("NPN",["c","b","e"],[(0,12),(-12,0),(0,-12)]))
        self.assertTrue(mirrored("JFET",["d","g","s"],[(-12,0),(0,-12),(12,0)],90))
        self.assertFalse(mirrored("R",["a","b"],[(0,12),(0,-12)]))

    def test_plain_cross(self):
        paths, groups, xs = self.cross()
        self.assertEqual({frozenset(g["pins"]) for g in groups}, {frozenset([0,1]),frozenset([2,3])})
        self.assertTrue(xs[0]["uncertain"])
        self.assertEqual(xs[0]["decision"], "pass_through")

    def test_dot(self):
        _, groups, xs = self.cross(True)
        self.assertEqual(len(groups[0]["pins"]),4)
        self.assertEqual(xs[0]["decision"], "join")
        self.assertFalse(xs[0]["uncertain"])

    def test_ring(self):
        wire = np.zeros((41,41), np.uint8)
        cv2.rectangle(wire,(5,5),(35,35),255,1)
        paths,groups,_ = trace(wire)
        self.assertEqual(len(groups),1)
        self.assertEqual(paths[0]["points"][0], paths[0]["points"][-1])

    def test_bridge_gap(self):
        wire = np.zeros((81,81), np.uint8)
        cv2.line(wire,(40,3),(40,77),255,1)
        cv2.line(wire,(4,40),(35,40),255,1)
        cv2.line(wire,(45,40),(77,40),255,1)
        paths,groups,xs = trace(wire, bridges=[(32,32,49,49)])
        self.assertEqual(sorted(len(g["paths"]) for g in groups), [1,2])
        self.assertEqual(xs[0]["decision"],"bridge_gap")

    def test_pins_separate_across_body(self):
        wire = np.zeros((51,101), np.uint8)
        cv2.line(wire,(5,25),(95,25),255,1)
        cv2.rectangle(wire,(35,18),(65,32),255,1)
        wires,sk,pins = cut_symbols(wire,[dict(id="c0",box=(34,17,67,34), **{"class":"resistor"})])
        _, groups, _ = topology(sk, wire, wires, pins)
        self.assertEqual(len(pins),2)
        self.assertEqual([len(g["pins"]) for g in groups],[1,1])

    def test_wire_through_ocr_box(self):
        gray = np.full((61,121),255,np.uint8)
        cv2.line(gray,(3,42),(117,42),0,2)
        cv2.putText(gray,"R1",(40,38),cv2.FONT_HERSHEY_SIMPLEX,.65,0,1)
        clean, _, accepted = remove_text(gray,[dict(polygon=[[35,18],[72,18],[72,46],[35,46]])])
        self.assertEqual(len(accepted),1)
        self.assertTrue(np.all(clean[42,3:118] == 0))
        self.assertFalse(ink(clean)[18:39,36:72].any())

    def test_skew_mapping(self):
        gray = np.full((241,321),255,np.uint8)
        for y in range(35,210,30):
            cv2.line(gray,(30,y),(270,y+16),0,2)
        _, matrix, changes = prepare(gray)
        self.assertIn("deskew",changes)
        original = np.array([[30,35],[270,51]],float)
        points = original @ matrix[:,:2].T + matrix[:,2]
        self.assertLess(abs(points[0,1]-points[1,1]),3)
        inverse = cv2.invertAffineTransform(matrix)
        np.testing.assert_allclose(points @ inverse[:,:2].T + inverse[:,2], original)

    def test_ammeter_and_voltmeter_export(self):
        gray = np.full((240, 320, 3), 255, np.uint8)
        result = {
            "source": "meter_test.png",
            "texts": [],
            "components": [
                {
                    "id": "v1",
                    "class": "voltage",
                    "polygon": [[20, 80], [60, 80], [60, 140], [20, 140]],
                    "pins": ["p1", "p2"],
                    "raw_orientation": {"direction": {"label": "up"}, "mirror": {"label": "normal", "score": 1}},
                },
                {
                    "id": "a1",
                    "class": "ammeter",
                    "polygon": [[100, 30], [140, 30], [140, 70], [100, 70]],
                    "pins": ["p3", "p4"],
                    "positive_direction": "left",
                    "raw_orientation": {"direction": {"label": "left"}, "mirror": {"label": "normal", "score": 1}},
                },
                {
                    "id": "r1",
                    "class": "resistor",
                    "polygon": [[180, 30], [240, 30], [240, 70], [180, 70]],
                    "pins": ["p5", "p6"],
                    "raw_orientation": {"direction": {"label": "left"}, "mirror": {"label": "normal", "score": 1}},
                },
                {
                    "id": "vm1",
                    "class": "voltmeter",
                    "polygon": [[180, 90], [240, 90], [240, 130], [180, 130]],
                    "pins": ["p7", "p8"],
                    "positive_direction": "left",
                    "raw_orientation": {"direction": {"label": "left"}, "mirror": {"label": "normal", "score": 1}},
                },
                {
                    "id": "g1",
                    "class": "gnd",
                    "polygon": [[20, 170], [60, 170], [60, 200], [20, 200]],
                    "pins": ["p9"],
                    "raw_orientation": {"direction": {"label": "down"}, "mirror": {"label": "normal", "score": 1}},
                },
            ],
            "pins": [
                {"id": "p1", "group": 1, "attached": True, "point": [40, 75]},
                {"id": "p2", "group": 0, "attached": True, "point": [40, 145]},
                {"id": "p3", "group": 1, "attached": True, "point": [95, 50]},
                {"id": "p4", "group": 2, "attached": True, "point": [145, 50]},
                {"id": "p5", "group": 2, "attached": True, "point": [175, 50]},
                {"id": "p6", "group": 0, "attached": True, "point": [245, 50]},
                {"id": "p7", "group": 2, "attached": True, "point": [175, 110]},
                {"id": "p8", "group": 0, "attached": True, "point": [245, 110]},
                {"id": "p9", "group": 0, "attached": True, "point": [40, 165]},
            ],
        }
        circuit, mapping, _ = export(result, gray)
        by_id = {p["id"]: p for p in circuit["parts"]}
        self.assertIn("AM1", by_id)
        self.assertEqual(by_id["AM1"]["k"], "AM")
        self.assertEqual(by_id["AM1"]["value"], 0)
        self.assertIn("VM1", by_id)
        self.assertEqual(by_id["VM1"]["k"], "VM")
        self.assertEqual(by_id["VM1"]["value"], 0)
        self.assertFalse(circuit.get("currents"))
        self.assertEqual(mapping["a1"]["pins"], {"p3": "AM1.a", "p4": "AM1.b"})
        self.assertEqual(mapping["vm1"]["pins"], {"p7": "VM1.a", "p8": "VM1.b"})
        # Differential voltmeter across R1 (neither pin on ground) also exports cleanly
        result["pins"][7]["group"] = 3
        result["pins"][5]["group"] = 3
        diff_circuit, _, _ = export(result, gray)
        self.assertEqual({p["k"] for p in diff_circuit["parts"]} >= {"AM", "VM"}, True)


if __name__ == "__main__":
    unittest.main()

