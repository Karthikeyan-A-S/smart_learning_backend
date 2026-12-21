"""Detection confidence policy for the 29 YOLO26m labels."""
MIN_CONFIDENCE = {
    "nmos": .65, "pmos": .65, "npn": .65, "pnp": .65,
    "resistor": .65, "capacitor": .65, "diode": .65, "inductor": .65,
    "dc_source_round": .65, "current": .65, "switch": .65, "amplifier": .65,
    "gnd": .65, "vdd": .65, "port": .65, "cross-line-curved": .65,
    "ammeter": .65, "voltmeter": .65, "zener_diode": .65, "jfet": .65,
    "scr": .65, "ujt": .65, "variable_resistor": .65, "ac_source_round": .65,
    "cro_round": .65, "rps_adjustable": .65, "battery_plates": .65,
    "source_round_plain": .65, "function_generator": .65,
}


def iou(a, b):
    x, y, r, t = a
    l, u, h, v = b
    overlap = max(0,min(r,h)-max(x,l)) * max(0,min(t,v)-max(y,u))
    return overlap / ((r-x)*(t-y) + (h-l)*(v-u) - overlap)


def recheck(components, predict):
    """Only corroborate the same object. Preserve geometry used by OCR and pins."""
    pending = []
    for c in components:
        label = c["model_label"]
        minimum = MIN_CONFIDENCE[label]
        if c["score"] < minimum:
            c["confidence_check"] = dict(minimum=minimum, initial=c["score"], retry=None)
            pending.append(c)
    if not pending:
        return
    alternatives = list(predict())
    for c in pending:
        check = c["confidence_check"]
        best = max(alternatives, key=lambda d: iou(c["box"], d["box"]), default=None)
        if best and iou(c["box"], best["box"]) >= .5:
            alternatives.remove(best)
            check.update(retry=best["score"], retry_label=best["model_label"])
            if best["model_label"] == c["model_label"]:
                c["score"] = max(c["score"], best["score"])
        check["unresolved"] = c["score"] < check["minimum"]


def review_netlist(net, analysis):
    items = []
    mapping = analysis["simulator_export"].get("parts", {})
    for c in analysis["components"]:
        check = c.get("confidence_check", {})
        if check.get("unresolved") or c.get("review_reason"):
            items.append(dict(id=c["id"], part=mapping.get(c["id"], {}).get("id"),
                              label=c["model_label"], polygon=c["polygon"], score=c["score"],
                              reason=c.get("review_reason"), **check))
    if items:
        if net.get("status") != "needs_review":
            net = dict(status="needs_review", reason="Confirm the flagged components before simulation.", candidate=net)
        net = dict(net, review_items=items)
    return net
