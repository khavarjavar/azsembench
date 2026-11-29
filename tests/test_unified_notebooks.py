"""Check matched bilingual data and statistical ingestion without GPU libraries."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'notebooks/01_azsembench_all_models_both_languages.ipynb'
STATS = ROOT / 'notebooks/02_azsembench_statistical_analysis.ipynb'


def cell(path, index):
    return ''.join(json.loads(path.read_text())['cells'][index]['source'])


def functions(path, index, namespace):
    tree = ast.parse(cell(path, index))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


class UnifiedNotebookTests(unittest.TestCase):
    def setUp(self):
        self.ns = {'np': np, 'pd': pd, 'zipfile': zipfile}
        functions(STATS, 4, self.ns)
        functions(STATS, 8, self.ns)

    def frame(self):
        return pd.DataFrame({'id': ['paws:test:001', 'paws:test:002'],
                             'gold': [0, 1], 'prediction': [0, 1],
                             'model': ['example'] * 2, 'condition': ['zero_shot'] * 2,
                             'task': ['paws'] * 2, 'language': ['en'] * 2,
                             'split': ['test'] * 2, 'seed': [42] * 2})

    def test_bilingual_loader_preserves_matched_test_ids_and_labels(self):
        raw = pd.read_csv(ROOT / 'data/model_ready/core_model_ready.csv', dtype={'source_id': str}, low_memory=False)
        ns = {'raw': raw, 'pd': pd, 'np': np, 'LANGUAGES': ['en', 'az'], 'TASKS': ['sts', 'paws']}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(cell(RUN, 5), ns)
        for task, count in [('sts', 1378), ('paws', 4980)]:
            en = ns['DATA']['en', task, 'test']
            az = ns['DATA']['az', task, 'test']
            self.assertEqual(len(en), count)
            self.assertEqual(en.id.tolist(), az.id.tolist())
            self.assertEqual(en.label.tolist(), az.label.tolist())
            self.assertEqual(en.sentence1.tolist(), raw.loc[(raw._task == task) & (raw._split == 'test'), 'sentence1_en'].tolist())
            ids = [set(ns['DATA']['az', task, split].id) for split in ['train', 'dev', 'test']]
            self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        ns['raw'].loc[ns['raw']._task.eq('paws'), 'sentence1_az'] = np.nan
        with self.assertRaisesRegex(ValueError, 'missing source/text'):
            ns['get_frame']('az', 'paws', 'test')

    def test_statistics_ignore_dev_and_reject_nonfinite_test(self):
        frame = self.frame()
        frame.loc[1, 'split'] = 'dev'
        normalized = self.ns['normalize_prediction_frame'](frame, 'example')
        self.assertEqual(len(normalized), 1)
        frame.loc[0, 'prediction'] = np.nan
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            self.ns['normalize_prediction_frame'](frame, 'example')

    def test_zip_and_csv_copies_deduplicate_but_conflicts_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            frame = self.frame()
            path = parent / 'example_predictions.csv'
            frame.to_csv(path, index=False)
            with zipfile.ZipFile(parent / 'export.zip', 'w') as archive:
                archive.write(path, path.name)
            actual = self.ns['load_predictions'](parent)
            self.assertEqual(len(actual), 2)
            self.assertTrue(actual.id.iloc[0].endswith('001'))
            frame.loc[0, 'prediction'] = 1
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'Conflicting duplicate'):
                self.ns['load_predictions'](parent)

    def test_pairing_rejects_partial_and_mismatched_gold(self):
        normalize = self.ns['normalize_prediction_frame']
        a = normalize(self.frame(), 'a')
        b = a.iloc[::-1].copy()
        aligned = self.ns['align'](a, b)
        self.assertTrue((aligned.pred_a == aligned.pred_b).all())
        with self.assertRaisesRegex(ValueError, 'identical test IDs'):
            self.ns['align'](a, b.iloc[:1])
        b.loc[0, 'gold'] = 1
        with self.assertRaisesRegex(ValueError, 'Mismatched gold'):
            self.ns['align'](a, b)

    def test_similarity_outputs_excluded_from_error_comparisons(self):
        frame = self.frame()
        frame['task'] = 'sts'
        frame['condition'] = 'existing'
        a = self.ns['normalize_prediction_frame'](frame, 'a')
        self.assertFalse(self.ns['align'](a, a).attrs['comparable_errors'])
        frame['condition'] = 'fine_tuned'
        b = self.ns['normalize_prediction_frame'](frame, 'b')
        self.assertTrue(self.ns['align'](b, b).attrs['comparable_errors'])


if __name__ == '__main__':
    unittest.main()
