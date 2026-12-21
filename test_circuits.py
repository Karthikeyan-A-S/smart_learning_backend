import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import jobs
import main
from test_support import test_api


class CircuitSaveTests(unittest.TestCase):
    def test_real_simulation_and_revisions(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(jobs,"DATA",Path(folder)):
            jobs.initialize()
            client=TestClient(test_api)
            net=dict(version=1,name="RC",duration=.005,probe="R1.b",parts=[
                dict(id="V1",k="V",value=1,x=100,y=100,rotation=0),
                dict(id="R1",k="R",value=1000,x=200,y=50,rotation=0),
                dict(id="C1",k="C",value=1e-6,x=300,y=100,rotation=0),
                dict(id="G1",k="G",value=0,x=100,y=200,rotation=0)],
                wires=[["V1.a","R1.a"],["R1.b","C1.a"],["C1.b","G1.a"],["V1.b","G1.a"]])
            url="/circuits/saved/rc"
            first=client.put(url+"?revision=0",json=net)
            self.assertEqual(first.status_code,200,first.text)
            self.assertGreater(first.json()["samples"],1)
            broken=dict(net,wires=net["wires"][1:])
            failure=client.put(url+"?revision=1",json=broken)
            self.assertEqual(failure.status_code,422)
            self.assertIn("terminal",failure.json()["detail"])
            self.assertEqual(client.get(url+"/netlist").json(),net)
            net["parts"][1]["value"]=2200
            self.assertEqual(client.put(url+"?revision=1",json=net).json()["revision"],2)
            self.assertEqual(client.put(url+"?revision=1",json=net).status_code,409)
            self.assertEqual(client.get(url+"/netlist?revision=1").json()["parts"][1]["value"],1000)
            self.assertEqual(client.get("/circuits/saved").json()[0]["netlist"],net)
            self.assertEqual(client.delete(url+"?revision=1").status_code,409)
            self.assertEqual(client.delete(url+"?revision=2").status_code,200)
            self.assertEqual(client.get(url+"/netlist?revision=1").status_code,404)
            self.assertEqual(client.get("/circuits/saved").json(),[])
