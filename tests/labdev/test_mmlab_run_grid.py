"""mmlab.jobs.run_grid: rows stacked into one map, one live row and one progress step each (offline)."""
import numpy as np


def test_run_grid_stacks_rows(monkeypatch):
    
    import mmlab.jobs as J
    class E:
        def __init__(s,cfg): s.cfg=type('c',(),{'expt':cfg})(); s.data={}
        def acquire(s,progress=False):
            x=np.linspace(0,1,5); s.data=dict(xpts=x,avgi=x*s.cfg.expt['flux_drive'][1],avgq=0*x)
    class St:
        def set_coupler_for(s,e): pass
    saved={}
    class Ctx:
        def live(s,*a,**k):
            class S: 
                def row(s,*a,**k): saved.setdefault('rows',[]).append(a[0])
            return S()
        def progress(s,a,b): pass
        def save(s,name,arrays,result,**k): saved['a']=arrays; saved['name']=name
    monkeypatch.setattr(J, "experiment_class", lambda n: type('SidebandGeneralExperiment',(),{}))
    monkeypatch.setattr(J, "LabdevStation", type('L',(),{'from_ctx':staticmethod(lambda c: St())}))
    monkeypatch.setattr(J, "make", lambda st,cls,cfg: E(cfg))
    r=J.run_grid(Ctx(),'x',{'flux_drive':['low',0,100,1]},'flux_drive.1',[1,2,3])
    assert saved['a']['avgi'].shape==(3,5) and saved['rows']==[0,1,2] and saved['name']=='SidebandGeneralGrid', saved
    assert np.allclose(saved['a']['avgi'][2], np.linspace(0,1,5)*3)
