"""Independent small arithmetic cases and resource-schedule invariants."""
import sys
from pathlib import Path
from dataclasses import replace
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demos.lut_feasibility import LUTConfig, PackedLUTWeights, lut_cost
from demos.run_lut_experiments import selected_images


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.c = LUTConfig(group=2, weight_bits=2, activation_bits=2, scheduled=True)

    def test_hand_computed_schedule(self):
        # Two groups; control=6, A=1/build=4/W=1/execute=4 each,
        # final writeback=1. Serial: 6 + 2*10 + 1 = 27.
        serial = lut_cost(1,4,1,self.c)
        weight = lut_cost(1,4,1,replace(self.c,overlap=True))
        double = lut_cost(1,4,1,replace(self.c,overlap=True,build_overlap=True,table_buffers=2))
        self.assertEqual(serial['cycles'],27)
        self.assertEqual(weight['cycles'],25)
        self.assertEqual(double['cycles'],21)
        # With only one group there is no next table build to hide.
        self.assertEqual(lut_cost(1,2,1,replace(self.c,overlap=True))['cycles'],
                         lut_cost(1,2,1,replace(self.c,overlap=True,build_overlap=True,table_buffers=2))['cycles'])

    def test_bus_builder_compute_do_not_double_book(self):
        for overlap in (False,True):
            for build_overlap in (False,True):
                for policy in ('retain','rebuild'):
                    c=replace(self.c,overlap=overlap,build_overlap=build_overlap,
                              table_buffers=2,table_policy=policy,output_tile=3)
                    r=lut_cost(2,7,8,c)
                    for resource in ('bus','builder','execute','control'):
                        events=sorted((e for e in r['events'] if e['resource']==resource),key=lambda e:e['start'])
                        for a,b in zip(events,events[1:]):
                            self.assertLessEqual(a['end'],b['start'])
                    self.assertEqual(sum(r['timeline_cycles'].values()),r['cycles'])
                    self.assertEqual(r['lookup_count'],2*4*8*2)
                    self.assertEqual(r['write_bytes'],2*8*4)
                    self.assertGreaterEqual(r['hidden_service_cycles'],0)

    def test_table_and_weight_dependencies(self):
        c=replace(self.c,overlap=True,build_overlap=True,table_buffers=2)
        r=lut_cost(1,9,7,c)
        events=r['events']
        # One activation staging buffer: never overwrite while builder reads it.
        builds=[e for e in events if e['kind']=='build']
        loads=[e for e in events if e['kind']=='activation_load']
        for previous, following in zip(builds, loads[1:]):
            self.assertLessEqual(previous['end'],following['start'])
        compute=[e for e in events if e['resource']=='execute']
        for e in compute:
            gi=e['group']
            build=next(v for v in events if v['kind']=='build' and v['group']==gi)
            load=next(v for v in events if v['kind']=='weight_load' and v['group']==gi)
            self.assertLessEqual(build['end'],e['start'])
            self.assertLessEqual(load['end'],e['start'])
            if gi>=2:
                activation=next(v for v in events if v['kind']=='activation_load' and v['group']==gi)
                self.assertLessEqual(compute[gi-2]['end'],activation['start'])

    def test_retained_table_capacity_and_rebuild_counts(self):
        c=replace(self.c,group=4,weight_bits=4,activation_bits=4,output_tile=4)
        retained=lut_cost(1,16,17,replace(c,table_policy='retain'))
        rebuilt=lut_cost(1,16,17,replace(c,table_policy='rebuild'))
        self.assertEqual(retained['table_builds'],4)
        self.assertEqual(rebuilt['table_builds'],20)
        self.assertEqual(retained['table_storage_bytes'],64)
        self.assertEqual(rebuilt['table_storage_bytes'],16)
        lut_cost(1,16,17,replace(c,table_policy='rebuild',local_memory_bytes=64))
        with self.assertRaises(ValueError):
            lut_cost(1,16,17,replace(c,table_policy='retain',local_memory_bytes=64))

    def test_invalid_resources(self):
        for changes in (dict(table_buffers=1,build_overlap=True),dict(output_tile=0),
                        dict(local_memory_bytes=-1),dict(bus_bytes=0),dict(table_policy='bad')):
            with self.assertRaises(ValueError):
                lut_cost(1,4,3,replace(self.c,**changes))

    def test_sample_selection(self):
        labels=np.tile(np.arange(10),3)
        ids=selected_images(labels,12)
        self.assertEqual(len(set(ids)),12)
        self.assertEqual(labels[ids[:10]].tolist(),list(range(10)))
        self.assertEqual(ids,selected_images(labels,12))


if __name__ == '__main__':
    unittest.main(verbosity=2)
