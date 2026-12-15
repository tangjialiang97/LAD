import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_provider.data_loader_folsom import SlidingWindowLogicalDailySolarDataset


class TestFolsomSplit(unittest.TestCase):
    def test_chronological_split_by_complete_day(self):
        # Twenty logical days distinguish 70/10/20 from the old 70/15/15 split.
        days = pd.date_range('2024-01-01 16:00', periods=20, freq='D')
        timestamps = [day + pd.Timedelta(minutes=5 * i) for day in days for i in range(100)]
        frame = pd.DataFrame(np.zeros((len(timestamps), 512 + 42 + 6), dtype=np.float32))
        frame.insert(0, 'timestamp', timestamps)

        for split, expected in [('train', days[:14]), ('val', days[14:16]), ('test', days[16:])]:
            with self.subTest(split=split), patch('pandas.read_csv', return_value=frame.copy()):
                dataset = SlidingWindowLogicalDailySolarDataset(
                    root_path='.', flag=split, features='M', seq_len_hours=4, pred_len_hours=2,
                    day_start_time_str='16:00', day_end_time_str='00:15', stride_minutes=10,
                )
                dates = [date for _, _, date in dataset._processed_logical_days_data]
                self.assertEqual(dates, list(expected.date))
