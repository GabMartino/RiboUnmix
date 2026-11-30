window.addEventListener('error',e=>{window.captureLabErrors=(window.captureLabErrors||[]).concat(e.message);});
window.addEventListener('load',()=>{
  const ready=window.MathJax&&MathJax.startup.promise?MathJax.startup.promise:Promise.resolve();
  ready.then(()=>{
    const $=id=>document.getElementById(id),checks=[];
    function check(name,condition){if(!condition)throw new Error(name);checks.push(name);}
    function changed(id,value){$(id).value=value;$(id).dispatchEvent(new Event(($(id).type==='range'||id==='start')?'input':'change',{bubbles:true}));}
    function invariants(){const state=window.captureLabState,r=state.result;
      return r.c.flat().every(v=>Number.isFinite(v)&&v>0&&v<=1)&&r.h.flat().every(v=>Number.isFinite(v)&&v>=0)&&
        (state.options.generation==='historical'?r.h.every(a=>Math.abs(a.reduce((s,v)=>s+v,0)/a.length-1)<1e-12):
          r.expectedReplicas.every((pair,d)=>pair.every((curve,k)=>curve.every((mu,i)=>Math.abs(mu-state.options.depth*r.biology[k][i]*r.c[d][i])<1e-10))));}
    check('current TASEP generation is the default',window.captureLabState.options.generation==='tasep'&&invariants());
    changed('generation','historical');check('historical normalization remains selectable',invariants()&&$('q1-legend').hidden);
    changed('generation','tasep');check('current generation restores actual TASEP references',invariants()&&!$('q1-legend').hidden);
    for(let c=1;c<=4;c++){document.querySelector('[data-case="'+c+'"]').click();check('case '+c+' switches and renders',window.captureLabState.options.case===c&&invariants());}
    for(const control of document.querySelectorAll('.knob input')){
      const original=control.value;changed(control.id,control.min);check(control.id+' minimum',invariants());changed(control.id,control.max);check(control.id+' maximum',invariants());changed(control.id,original);
    }
    for(let i=0;i<6;i++){changed('transcript',i);check('actual transcript '+i,window.captureLabState.result.K.length===window.captureLabState.payload.examples[i].K.length&&invariants());}
    changed('seed',20261009);changed('motifLength',4);check('alternate bank and 4-base motifs',invariants());
    document.querySelector('[data-case="2"]').click();
    for(const p of [0.1,0.25,0.5,1,2,5,10]){changed('concentration',p);check('concentration '+p,invariants());}
    for(const mode of ['saved','uniform','one']){changed('mixtureMode',mode);check('mixture '+mode,invariants());}
    changed('fixedIndex',1);check('boundary choice',window.captureLabState.options.fixedIndex===1&&invariants());
    document.querySelector('[data-case="3"]').click();changed('rank',0);check('remove pair interaction',invariants());
    document.querySelector('[data-challenge="shared"]').click();
    let r=window.captureLabState.result;
    check('shared experiment: every library agrees on a biased shape',r.h.every(a=>a.every((v,i)=>Math.abs(v-r.h[0][i])<1e-12))&&r.metrics[0].relativeError>0.1&&Math.abs(r.metrics[0].relativeError-r.poolMetrics.relativeError)<1e-10);
    document.querySelector('[data-challenge="neutral"]').click();
    r=window.captureLabState.result;
    check('neutral capture preserves biological shape and loses material',r.metrics[0].relativeError<1e-10&&r.h[0].reduce((s,v)=>s+v,0)/r.h[0].length<1);
    document.querySelector('[data-challenge="interactions"]').click();check('GC-only experiment',window.captureLabState.options.case===3&&window.captureLabState.options.gcSD===0.8&&invariants());
    document.querySelector('[data-challenge="boundaries"]').click();check('boundary experiment',window.captureLabState.options.case===2&&invariants());
    changed('span',120);changed('start',15);check('zoom and pan',document.getElementById('range-label').textContent.startsWith('Showing 15–134'));
    changed('inspect-position',40);check('codon inspection',document.getElementById('position-value').textContent==='40');
    $('show-noise').checked=true;$('show-noise').dispatchEvent(new Event('change',{bubbles:true}));
    check('count sampling rendered',window.captureLabState.result.replicas.length===2&&document.querySelectorAll('#profile-chart circle').length>0);
    const oldSeed=window.captureLabState.options.noiseSeed;$('resample').click();check('new sampling seed',window.captureLabState.options.noiseSeed===oldSeed+1);
    for(const C of [0.25,2,20]){changed('depth',C);check('read depth '+C,window.captureLabState.result.expected[0].every((v,i)=>Math.abs(v-C*window.captureLabState.result.h[0][i])<1e-12));}
    $('reset-lab').click();check('restore defaults',window.captureLabState.options.strength===1&&!window.captureLabState.options.noise&&invariants());
    changed('transcript',0);changed('span',0);changed('start',0);document.querySelector('[data-case="1"]').click();
    // Test the generated downloads without saving any automatic browser downloads.
    const blobs=[];const originalCreate=URL.createObjectURL,originalClick=HTMLAnchorElement.prototype.click;
    URL.createObjectURL=blob=>{blobs.push(blob);return originalCreate(blob);};HTMLAnchorElement.prototype.click=function(){};
    $('download-csv').click();$('download-svg').click();
    URL.createObjectURL=originalCreate;HTMLAnchorElement.prototype.click=originalClick;
    check('CSV and SVG download creation',blobs.length===2&&blobs[0].type==='text/csv'&&blobs[1].type==='image/svg+xml');
    check('no runtime errors',!(window.captureLabErrors||[]).length);
    check('no MathJax errors',!document.querySelector('[data-mjx-error],mjx-merror'));
    document.documentElement.style.scrollBehavior='auto';
    $('playground').scrollIntoView({behavior:'instant',block:'start'});
    const report=document.createElement('script');report.id='browser-validation-report';report.type='application/json';
    report.textContent=JSON.stringify({checks,errors:window.captureLabErrors||[],math:document.querySelectorAll('mjx-container').length,mathStatus:document.documentElement.dataset.mathStatus,
      viewport:window.innerWidth,bodyWidth:document.body.scrollWidth,controlCount:document.querySelectorAll('.knob input').length,overflowElements:Array.from(document.querySelectorAll('body *')).filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.right>window.innerWidth+1;}).slice(0,18).map(e=>({tag:e.tagName,id:e.id,class:e.className.baseVal===undefined?e.className:e.className.baseVal,rect:e.getBoundingClientRect().toJSON()}))});document.body.append(report);
  }).catch(error=>{const p=document.createElement('script');p.id='browser-validation-report';p.type='application/json';p.textContent=JSON.stringify({failure:error.stack,errors:window.captureLabErrors||[]});document.body.append(p);});
});
