"""Resource fixes must preserve exact evidence and acquisition gradients."""
import json,unittest
from pathlib import Path
import torch
from .compact import W,canonical
from .train import Data
from .information_training_io_v2 import Inputs
from .test_information_selector import SeparateInformation
from .information_selector_v1 import relevant_requests
from .information_feature_cache_v1 import relevance_loss_encoded

class BoundedIO(unittest.TestCase):
    def test_real_bounded_read_matches_existing_verified_reader(self):
        m=json.loads((W/'combat_rebuild/query_run_005/training/MANIFEST.json').read_bytes())
        data=Data([m['games'][0]['compact']]);inputs=Inputs(data,'cpu');game=next(iter(data.readers))
        for index in (0,25,100):
            original=data.readers[game].read(data.indices[game][index]);bounded=inputs.frame(dict(game=game,index=index))
            self.assertEqual(canonical(original),canonical(bounded));self.assertEqual(len(inputs.frames),1)
    def test_cached_query_features_preserve_loss_and_gradients(self):
        SeparateInformation.setUpClass();q,o,c,s,m,t=SeparateInformation().setup_models()
        rows=[dict(decision=dict(opcode=48,actor_id=50001,argument_symbol='abilities:294'))]
        a,ca=s.relevance_loss(o,rows);a.backward();before={n:p.grad.clone() if p.grad is not None else None for n,p in s.named_parameters()}
        s.zero_grad();b,cb=relevance_loss_encoded(s,s.tensors(o),relevant_requests(rows,o));b.backward()
        self.assertEqual(ca,cb);self.assertTrue(torch.equal(a,b))
        for n,p in s.named_parameters():
            self.assertTrue((p.grad is None and before[n] is None) or torch.equal(p.grad,before[n]),n)

if __name__=='__main__':unittest.main()
