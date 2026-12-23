"""Generate isolated Python adapter copies from pinned RosterV1 entry points."""
def generate(root,tree,pin,one,span):
    out=tree/'python'
    if out.resolve()!=out:
        raise ValueError('private runtime path')
    out.mkdir(exist_ok=True)
    r=pin(root/'p5_roster.py','47c9598a7129631c49d53c2ab2ca0daf3e87247022acae5a5eabed175233f3df')
    r=one(r,'ROOT = Path(__file__).resolve().parent','ROOT = Path(__file__).resolve().parents[4]')
    r=span(r,'    legacy = n==1','    need(isinstance(episode', '''    need(n==1 and not holdout and map_id in OLD, '1v1 audit maps only')
    legacy=False  # every opponent must use the same R1 wire and U1 DLL
    m=MAP_CATALOG[map_id]
    need(m.slots>=2,'map capacity')
''')
    (out/'u_roster.py').write_text(r,'utf8')
    s=pin(root/'p5_scar.py','2f2fd0bf3f029864221127af7d0ab82771e7c2d47cde7457e0cec393502fff55')
    s=one(s,'from p5_roster','from u_roster')
    s=one(s,'path.write_text(preamble(d)+text,','from scar import instrument\n    path.write_text(preamble(d)+instrument(text),')
    (out/'u_scar.py').write_text(s,'utf8')
    w=pin(root/'p5_worker.py','43efed4fdcef10ccf00a644474c6b206eb817c20003bc0f19f6eb573ed1ef71e')
    w=w.replace('from p5_roster','from u_roster').replace('import p5_scar','import u_scar as p5_scar')
    w=w.replace('.gym_pool_p5_', '.gym_pool_p5_u1_')
    w=one(w,'bootstrap_timeout=90.', 'bootstrap_timeout=135.')
    w=one(w,"ROOT/'hook/build/p5/bin/Release/coh2_fastsim_bridge.dll'",
          "Path(__file__).resolve().parents[1]/'bin/Release/coh2_fastsim_bridge.dll'")
    w=span(w,'def weights(','def read(','from policy import weights\n\n\n')
    w=one(w,"'P5|GYM_|gym_engine|", "'P5|U1_|TTC2_|GYM_|gym_engine|")
    w=one(w,"    d=task['roster']",'''    need(task.get("live") is True and task.get("purpose") in ("smoke","train","eval"),"live contract")
    d=task['roster']''')
    w=one(w,"job=Path(tempfile.mkdtemp(prefix='.gym_pool_p5_u1_',dir=ROOT)).resolve()",
          "from pool_storage import make_job, remove_pool\n    job=make_job(out)")
    w=one(w,'shutil.rmtree(job)','remove_pool(job)')
    w=one(w,'            world,tick=reader.stamp()', '''            if now-start>=task.get("limit",hard) or time.time()>=task["deadline"]:
                raise TimeoutError("episode deadline")
            world,tick=reader.stamp()''')
    w=one(w,"    main(Path(sys.argv[1]))",'''    raise SystemExit("use run.py --live")''')
    w=one(w,"    need(out.is_relative_to(ROOT)", "    from policy import BUILD as ROOT\n    need(out.is_relative_to(ROOT)")

    w=one(w,'        sess=adapter.launch(req,job)',"""        from safety import before_launch, clear_loose
        clear_loose(root)
        before_launch(out,task)
        sess=adapter.launch(req,job)""")
    # Allow the terminal callback to unwind before requesting shutdown.
    # Preserve the adapter's own exit verdict and retain the complete result.
    w=one(w,"            if 'GYM_TRAJ_COMMIT' in read(raw):", """            if 'GYM_TRAJ_COMMIT' in read(raw):
                time.sleep(.20)""")
    w=one(w,"                stop=adapter.shutdown(sess)", """                stop=adapter.shutdown(sess)
                r['shutdown_evidence']=dict(residual=list(stop.residual_pids),
                    restored=stop.loose_files_restored,files=list(stop.residual_files),
                    failures=list(stop.details.get('failures',[])))""")
    # Preserve the native sampler so throughput regressions can be decomposed
    # without a second process watching the short-lived scratch directory.
    w=w.replace('P5|U1_|TTC2_',r'P5|CM |V2_|CMD_FAIL|U1_|TTC2_|PROF2')
    (out/'u_worker.py').write_text(w,'utf8')
    v=pin(root/'p5_ppo.py','9e0a92d5f6a3734980e936750e1d28790a5ef13ed8bf18899651544c24964713')
    v=v[:v.index('def regions(')].replace('from p5_roster','from u_roster').replace('from p5_worker','from u_worker')
    v=one(v,'0x47594d34','0x32544a55')
    # A rejected command is a real on-policy outcome. Never drop a loss for it.
    v=one(v,'h[19]!=0','h[19]<0')
    v=one(v,"'P5_END.checked',end['checked'],h[18]", "'P5_END.checked',end['checked'],h[18]+h[19]")
    (out/'u_reader.py').write_text(v,'utf8')
