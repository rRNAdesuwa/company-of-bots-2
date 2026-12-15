"""Offline controls for the opt-in PPO path and isolated native games."""
import contextlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import train_native as trainer

ROOT=Path(__file__).resolve().parent


class Expert2Tests(unittest.TestCase):
    def test_stop_limits_checked_before_staging(self):
        for name,value in [('--target-kl','0.025'),('--target-kl','-0.0001'),
                           ('--target-kl','nan'),('--entropy-temp','inf'),('--entropy-temp','-1')]:
            args=['train_native.py','--faction','german','--init-model','dummy','--out-dir','unused',
                  '--reuse-archives', name,value]
            with self.subTest(name=name,value=value), patch.object(sys,'argv',args), \
                 patch.object(trainer.signal,'signal'),patch.object(trainer,'run') as run, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trainer.main()
            run.assert_not_called()

    @unittest.skipUnless(sys.platform=='win32' and shutil.which('gcc'),'Windows and WinLibs')
    def test_entropy_derivative_and_forced_actions(self):
        src=r'''
#define main ignored_updater
#include "native_ppo_update.c"
#undef main
#include <assert.h>
static float neg_entropy(const float *z, int n, float t) {
    float p[3], v=0;
    compute_softmax_probs(z,n,t,p);
    for(int j=0;j<n;j++) v+=p[j]*logf(p[j]);
    return v;
}
int main(void) {
    float z[3]={4.f,2.f,-1.f}, warm[3], cold[3];
    entropy_gradient(z,3,.8f,warm);
    entropy_gradient(z,3,.16f,cold);
    assert(top_at(z,3,.16f)>.999f && top_at(z,3,.8f)<.95f);
    assert(warm[0]>0 && warm[1]<0 && warm[0]>100*cold[0]);
    assert(fabsf(warm[0]+warm[1]+warm[2])<1.e-6f);
    for(int j=0;j<3;j++){
        float orig=z[j];
        z[j]=orig+.001f; float pos=neg_entropy(z,3,.8f);
        z[j]=orig-.001f; float neg=neg_entropy(z,3,.8f);
        z[j]=orig;
        assert(fabsf((pos-neg)/.002f-warm[j])<.0003f);
    }
    GymMicStep s={0};
    s.ord_mask=1u<<10; assert(!micro_choice(&s));
    s.ord_mask|=1u; assert(micro_choice(&s));
    entropy_gradient(z,1,.8f,warm); assert(warm[0]==0);
    return 0;
}'''
        with tempfile.TemporaryDirectory(dir=ROOT) as td:
            exe=Path(td)/'grad.exe'
            subprocess.run(['gcc','-std=c11','-O1','-I',str(ROOT),'-x','c','-','-o',exe,'-lm'],
                           check=True,input=src,text=True,cwd=td,env=dict(os.environ,TEMP=td,TMP=td))
            subprocess.run([exe],check=True,cwd=td)

if __name__=='__main__':
    unittest.main()
