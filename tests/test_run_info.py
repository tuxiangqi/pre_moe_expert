import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moe_prediction.run_info import default_output_dir, detect_git_info, detect_host_ip, write_run_meta


class RunInfoTest(unittest.TestCase):
    def test_host_ip_override_and_cluster_detection(self):
        with patch.dict(os.environ, {'RUN_HOST_IP': '192.168.81.13'}, clear=False):
            self.assertEqual(detect_host_ip(), '192.168.81.13')

        with patch.dict(os.environ, {'RUN_HOST_IP': '', 'SLURM_SUBMIT_HOST': 'ccnl-mgmt01.scc.idea'}, clear=False), \
             patch('moe_prediction.run_info._run_cmd', return_value='10.0.0.24'), \
             patch('socket.gethostname', return_value='hgx024'):
            self.assertEqual(detect_host_ip(), '192.168.77.1')

        with patch.dict(os.environ, {'RUN_HOST_IP': '', 'SLURM_SUBMIT_HOST': ''}, clear=False), \
             patch('moe_prediction.run_info._run_cmd', return_value='192.168.73.13 192.168.81.13 172.17.0.1'), \
             patch('socket.gethostname', return_value='ccnl13a.scc.idea'):
            self.assertEqual(detect_host_ip(), '192.168.81.13')

    def test_default_output_dir_and_run_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ,
                {
                    'RUN_HOST_IP': '192.168.77.1',
                    'RUN_GIT_TAG': 'a23249d',
                    'RUN_TIMESTAMP': '20261130_140000',
                    'SLURM_JOB_ID': '',
                },
                clear=False,
            ):
                out = default_output_dir(Path(tmp) / 'P0_s4')
                self.assertTrue(out.endswith('P0_s4_20261130_140000_192.168.77.1_a23249d'))
                meta = write_run_meta(out, extra={'prediction': 'P0_s4'})
                saved = json.loads((Path(out) / 'run_meta.json').read_text())
                self.assertEqual(saved['host_ip'], '192.168.77.1')
                self.assertEqual(saved['git_tag'], 'a23249d')
                self.assertEqual(saved['prediction'], 'P0_s4')
                self.assertEqual(saved['started_at'], meta['started_at'])

    def test_git_info_reads_repo_head(self):
        info = detect_git_info()
        self.assertTrue(info['git_tag'] and info['git_tag'] != 'nogit')
        self.assertEqual(len(info['git_commit']), 40)


if __name__ == '__main__':
    unittest.main()
