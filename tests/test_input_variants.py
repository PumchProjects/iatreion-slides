import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.collect import compare_input_variants, predictions


class InputVariantTest(unittest.TestCase):
    def test_collection_keeps_windows_distinct_and_joins_same_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for cohort in ['AIBL', 'AIBL_mri90', 'AIBL_mri180']:
                folder = root / 'predictions' / cohort
                folder.mkdir(parents=True)
                np.savez_compressed(
                    folder / 'predictions.npz',
                    sample_id=['a', 'b', 'c', 'd'],
                    y_true=[0, 1, 0, 1],
                    y_score=[[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.4, 0.6]],
                    y_pred=[0, 1, 0, 1],
                    y_mask=[False] * 4,
                    outer_fold=[-1] * 4,
                    inner_fold=[-1] * 4,
                    kind=['external'] * 4,
                    threshold=[0.55] * 4,
                )
                meta = dict(
                    run_id='r',
                    setting='logs_not_imputed',
                    model='xgboost',
                    inference_engine='tree',
                    prediction_kind='calibrated_fusion',
                    stage='external',
                    cohort=cohort,
                    subset='h-mmse_h-mri',
                    train_cohort='4500',
                    feature_scheme='clinical',
                    task='MMSE',
                    positive_index=1,
                    threshold_source='development_oof_final',
                    label_version='baseline_ols_le3_v1',
                    fusion_fit_engine='tree',
                    fusion_artifacts=[{'sha256': 'frozen'}],
                )
                (folder / 'predictions.json').write_text(json.dumps(meta))
            labels = pd.DataFrame(
                dict(
                    cohort='AIBL',
                    subject_id=list('abcd'),
                    definition='main',
                    label=[0, 1, 0, 1],
                    label_version='baseline_ols_le3_v1',
                )
            )
            result = predictions(root, ['r'], labels)
            self.assertEqual(set(result.cohort), {'AIBL'})
            self.assertEqual(
                set(result.evaluation_variant), {'same_visit', 'mri90', 'mri180'}
            )
            self.assertEqual(result.configuration.nunique(), 3)
            np.testing.assert_array_equal(result.y_true, result.y_true_baseline)
            compare_input_variants(result, root / 'D5', 20, 42)
            paired = pd.read_csv(root / 'D5/paired_input_variants.csv')
            self.assertEqual(
                len(paired[['variant_a', 'variant_b']].drop_duplicates()), 3
            )
            np.testing.assert_allclose(paired.difference.dropna(), 0)
            self.assertTrue(paired.n_common.eq(4).all())
            result.loc[result.evaluation_variant.eq('mri90'), 'threshold'] = 0.7
            with self.assertRaises(AssertionError):
                compare_input_variants(result, root / 'D5', 20, 42)


if __name__ == '__main__':
    unittest.main()
