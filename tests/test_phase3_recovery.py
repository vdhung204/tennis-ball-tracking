"""Recovery must retain finished weights and retry interrupted work correctly."""
from pathlib import Path
import hashlib,importlib.util,json,os,tempfile,unittest,zipfile
from unittest.mock import patch

SOURCE=Path(__file__).resolve().parents[1]/'experiments/phase3_colab/restore_yolo_progress.py'

class RecoveryContracts(unittest.TestCase):
    def exercise(self,stage,include_matrix=False):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);own=root/'drive';own.mkdir()
        content=root/'content';content.mkdir()
        run='yolo_blur_scale_v2';saved=own/run;saved.mkdir()
        (saved/'status.json').write_text(json.dumps(dict(stage=stage)))
        (saved/'weights').mkdir()
        (saved/'weights/last.pt').write_bytes(b'native-checkpoint-with-optimizer')
        (saved/'weights/epoch01.pt').write_bytes(b'native-checkpoint-with-optimizer')
        (saved/'history.json').write_text('[]')
        evaluation=own/'phase3_evaluation';evaluation.mkdir()
        (evaluation/'finished.json').write_text('{"ok": true}')
        (evaluation/'unfinished.json.sync.tmp').write_text('incomplete bytes')
        if include_matrix:
            recovery=own/'recovery';recovery.mkdir()
            relative='phase2_runs/cnn_balanced_probe_v2/weights/epoch01.pt'
            payload=b'another-trained-native-epoch'
            manifest=[dict(path=relative,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())]
            with zipfile.ZipFile(recovery/'phase2_full_checkpoint_matrix.zip','w') as archive:
                archive.writestr(relative,payload)
                archive.writestr('phase2_full_checkpoint_matrix_manifest.json',json.dumps(manifest))
        queue=content/'phase2_control/queue';queue.mkdir(parents=True)
        name='009_yolo_probe.json'
        (queue/name).write_text(json.dumps(dict(command=['python3','train.py'],configuration={})))
        result=content/'phase2_control/results'/name;result.parent.mkdir()
        (result).write_text(json.dumps(dict(stage='failed',error='interrupted')))
        spec=importlib.util.spec_from_file_location('recovery_under_test',SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        real_path=Path
        def sandbox_path(value):
            value=str(value)
            return content/value.removeprefix('/content/').lstrip('/') if value.startswith('/content/') else content if value=='/content' else real_path(value)
        with patch.dict(os.environ,{'TENNIS_RUN_DIR':str(own)}),patch.object(module,'Path',sandbox_path):
            module.restore()
        return content,queue,name,result

    def test_completed_job_keeps_weights_for_later_evaluation(self):
        content,queue,name,result=self.exercise('complete')
        self.assertEqual(json.loads(result.read_text())['stage'],'complete')
        self.assertEqual((content/'phase2_runs/yolo_blur_scale_v2/weights/last.pt').read_bytes(),b'native-checkpoint-with-optimizer')
        self.assertNotIn('--resume',json.loads((queue/name).read_text())['command'])

    def test_interrupted_job_resumes_and_preserves_failed_attempt(self):
        content,queue,name,result=self.exercise('checkpoint_saved_validation')
        self.assertFalse(result.exists())
        self.assertEqual(json.loads((queue/name).read_text())['command'].count('--resume'),1)
        attempts=list((content/'phase2_control/attempts').glob('*.json'))
        self.assertEqual(len(attempts),1)
        self.assertEqual(json.loads(attempts[0].read_text())['error'],'interrupted')

    def test_only_completed_evaluation_files_are_restored(self):
        content,_,_,_=self.exercise('complete')
        self.assertEqual(json.loads((content/'phase3_evaluation/finished.json').read_text()),{'ok':True})
        self.assertFalse((content/'phase3_evaluation/unfinished.json.sync.tmp').exists())

    def test_saved_epoch_matrix_is_verified_and_made_available(self):
        content,_,_,_=self.exercise('complete',include_matrix=True)
        self.assertEqual((content/'phase2_runs/cnn_balanced_probe_v2/weights/epoch01.pt').read_bytes(),b'another-trained-native-epoch')
        ready=json.loads((content/'phase2_control/full_checkpoint_matrix_ready.json').read_text())
        self.assertEqual(ready['files'][0]['sha256'],hashlib.sha256(b'another-trained-native-epoch').hexdigest())

if __name__=='__main__':unittest.main()
