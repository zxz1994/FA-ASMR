import unittest

from tools.evaluate_speaker_ownership import evaluate


class MetricsTests(unittest.TestCase):
    def test_only_verified_events_count_and_conflicts_are_not_omissions(self):
        cues = {"01": [(1.,2., "甲", "ここ！"), (1.2,3., "乙", "何？"),
                       (5.,6., "乙", "はい"), (8.,9., "甲", "そう"),
                       (8.,9., "乙", "そう"), (28.,29., "乙", "来た")]}
        labels = [dict(track="01", speaker=s, text=t, start=start, **extra)
                  for s,t,start,extra in [
                      ("甲","ここ",1.,dict(overlap="pair")),
                      ("乙","何",1.3,dict(overlap="pair")),
                      ("甲","はい",5.,{}), ("甲","そう",8.,{}),
                      ("甲","消えた",9.,{}), ("乙","来た",20.,{}),
                      ("乙","不明",0.,dict(uncertain=True))]]
        result = evaluate(labels, cues)
        self.assertEqual([x["status"] for x in result["events"]],
                         ["hit","hit","wrong_speaker","duplicate","missing","shifted","uncertain"])
        self.assertEqual(result["verified"], 6)
        self.assertEqual(result["overlap_kept"], 1)
        self.assertEqual(result["overlap_total"], 1)
