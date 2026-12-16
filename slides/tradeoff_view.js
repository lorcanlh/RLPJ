// The slide and the offline full-size chart use the same 30 measured points.
(function () {
  'use strict';
  const scans = window.speedRisk;
  const find = (data, series, setting='') => {
    const p = data.points.find(p=>p.series===series && p.setting===setting);
    if (!p) throw Error('缺少测试点 '+series+' '+setting);
    return p;
  };
  const fmt = n => n.toFixed(2).replace('-', '−');
  const delta = n => (n>0?'+':'')+fmt(n);
  const percent = n => fmt(n)+'%';
  const bar = (value, color, max=100) => '<div class="rx-track"><i style="width:'+(value/max*100)+'%;background:'+color+'"></i></div>';

  function baselines(slide,data) {
    const base = slide.querySelector('.rx-baseline.with-ppo');
    let html = '<div><span>决策方法</span><span>碰撞率</span><span>碰撞率（0–100%）</span><span>碰撞回合数</span><span>平均车速</span></div>';
    for (const [series, label, color] of [
      ['rule','规则策略','#007971'],['ddqn','Double DQN','#ae4534'],['ppo','PPO','#956440'],['iqn','IQN（α = 1）','#657481']
    ]) {
      const p = find(data,series,series==='iqn'?'1':'');
      html+='<div data-series="'+series+'"><span>'+label+'</span><span>'+percent(p.crash_rate_pct)+'</span>'+
        '<span>'+bar(p.crash_rate_pct,color)+'</span><span>'+p.crashes+' / '+p.n+'</span><span>'+fmt(p.mean_speed_ms)+' m/s</span></div>';
    }
    base.innerHTML = html;
    const diagnostics=window.ppoReward.filter(p=>p.algorithm==='ppo' && p.split===data.split);
    const source=diagnostics.find(p=>p.reward==='source');
    const usual=find(data,'ppo');
    slide.querySelector('.ppo-contrast').textContent='PPO 选概率最大的动作。换用归一化奖励重新训练后，碰撞回合数由 '+usual.crashes+' 减至 '+source.crashes+'，均速从 '+fmt(usual.mean_speed_ms)+' 降至 '+fmt(source.mean_speed_ms)+' m/s。';
    let view='<div><span>奖励函数</span><span>测试时的动作选择</span><span>碰撞回合数</span><span>碰撞率</span><span>均速（m/s）</span></div>';
    for (const p of diagnostics) {
      const reward=p.reward==='source'?'归一化奖励':'分项奖励';
      const basis=p.policy==='mode'?'选概率最大的动作':'按动作概率采样';
      view+='<div><span>'+reward+'</span><span>'+basis+'</span><span>'+p.crashes+'</span>'+
        '<span>'+percent(p.crash_rate_pct)+'</span><span>'+fmt(p.mean_speed_ms)+'</span></div>';
    }
    slide.querySelector('.ppo-grid').innerHTML=view;
    const sample=window.ppoExample[data.split];
    const batch=data.split==='test'?'原测试':'复测';
    const actions=sample.probabilities.map((v,i)=>{
      const best=i===sample.mode_actions[0];
      return '<li class="'+(best?'pick':'')+'">'+sample.action_names[i]+'<b>'+percent(100*v)+'</b>'+
        bar(v*100,best?'#007971':'#77838a')+'</li>';
    });
    slide.querySelector('.ppo-example').innerHTML='<div><h3>第一步，'+sample.action_names[sample.mode_actions[0]]+'的概率最高</h3>'+
      '<p>'+batch+'，分项奖励，训练种子 '+sample.train_seed+'<br>测试种子 '+sample.episode_seed+'，第 '+sample.checkpoint_step.toLocaleString("en-US")+' 步的模型</p></div>'+
      '<ul aria-label="五个动作的概率">'+actions.join('')+'</ul>';
  }

  // A new training cohort gets its own panel, never pooled with the original runs.
  function repeatPanel(run) {
    const c=run.comparison;
    return {split:c.split,comparison:c,points:[
      {series:'iqn',setting:'1',mean_speed_ms:run.unmodified_speed_ms,crash_rate_pct:100*run.unmodified_crashes/c.n},
      {series:'matched',setting:'',mean_speed_ms:c.matched_speed_ms,crash_rate_pct:c.matched_crash_pct},
      {series:'iqn',setting:'0.25',mean_speed_ms:c.target_speed_ms,crash_rate_pct:c.target_crash_pct}
    ]};
  }
  function speedControl(slide,data) {
    const method=slide.querySelector('.speed-method');
    if(!method.dataset.original)method.dataset.original=method.textContent;
    method.textContent=data.split==='independent'
      ?'另用种子 3、4、5 训练三个模型，重新校准减速规则。校准和测试各用 100 组新的初始车流，均速对照仍按校准概率加权。'
      :method.dataset.original;
    const limit=data.split==='independent'?Math.max(40,Math.ceil(Math.max(...data.points.map(p=>p.crash_rate_pct))/10)*10):40;
    let rows = '<div><span>决策方法</span><span>均速（m/s）</span><span>碰撞率（0–'+limit+'%）</span><span></span></div>';
    const settings = [
      [find(data,'iqn','1'),'按期望回报','IQN，α = 1','#657481'],
      [find(data,'matched'),'均速对照','α = 1，另设减速阈值','#a7442e'],
      [find(data,'iqn','0.25'),'按下尾均值','IQN，α = 0.25','#007971']
    ];
    for (const [p,label,info,color] of settings) {
      rows+='<div class="'+(p.setting==='0.25'?'alpha-line':'')+'"><b>'+label+'<small>'+info+'</small></b>'+
        '<span>'+fmt(p.mean_speed_ms)+'</span><span>'+bar(p.crash_rate_pct,color,limit)+'</span><b>'+percent(p.crash_rate_pct)+'</b></div>';
    }
    slide.querySelector('.speed-rows').innerHTML=rows;
    const c=data.comparison;
    const ci=(a,b)=>'<span>95% 置信区间　['+fmt(a)+', '+fmt(b)+']</span>';
    slide.querySelector('.speed-effect').innerHTML='<h3>IQN（α = 0.25）减去均速对照</h3>'+
      '<div>平均车速差</div><b>'+delta(c.speed_delta_ms)+'<small>m/s</small></b>'+ci(c.speed_low_ms,c.speed_high_ms)+
      '<div class="speed-lower">碰撞率差</div><b>'+delta(c.crash_delta_pp)+'<small>个百分点</small></b>'+ci(c.crash_low_pp,c.crash_high_pp);
  }

  function frontier(slide,data,chosen,zoomed) {
    const get=(s,a)=>find(data,s,a);
    const sx=x=>67+(x-(zoomed?20:19.5))*755/(zoomed?1.75:7), sy=y=>401-y*(zoomed?36:9.35);
    const ink='#223a49', plainColor='#00766c', maskedColor='#a25d0e';
    const zoom=slide.querySelector('.risk-zoom');
    zoom.textContent=zoomed?'返回全图':'放大左下角';
    zoom.setAttribute('aria-pressed',String(zoomed));
    slide.querySelector('svg').setAttribute('aria-label',zoomed
      ?'低碰撞率区域，显示 α 为 0.5、0.25、0.1 时两种策略的实测结果'
      :'四种 α 下的车速与碰撞率。实线为不用掩码的 IQN，虚线为测试时使用掩码的 IQN，菱形为规则策略。');
    const path=(d,color,width,extra='')=>'<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" '+extra+'/>';
    const label=(x,y,txt,anchor='middle',style='tick',color=ink)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+style+'" fill="'+color+'">'+txt+'</text>';
    const dot=(x,y,color)=>'<circle cx="'+x+'" cy="'+y+'" r="8" fill="#f6f4ef" stroke="'+color+'" stroke-width="3.5"/>';
    const box=(x,y,color)=>'<rect x="'+(x-5.5)+'" y="'+(y-5.5)+'" width="11" height="11" stroke="#f6f4ef" stroke-width="1" fill="'+color+'"/>';
    let plot=label(0,28,'碰撞率（%）','start','axis-label');
    for(const [text,col,x,marker] of [['不用掩码',plainColor,231,dot],['测试时用掩码',maskedColor,427,box]]) {
      plot+=path('M'+(x-23)+' 21h46',col,3,marker===box?'stroke-dasharray="8 5"':'')+marker(x,21,col)+label(x+32,29,text,'start','series-key',col);
    }
    for (const y of zoomed?[0,2,4,6,8]:[0,5,10,15,20,25,30,35]) {
      plot+=path('M67 '+sy(y)+'H822',y===0?'#77838a':'#d4d1c8',y===0?2:1.3)+label(48,sy(y)+7,String(y),'end');
    }
    for (const x of zoomed?[20,20.25,20.5,20.75,21,21.25,21.5,21.75]:[20,21,22,23,24,25,26]) {
      plot+=path('M'+sx(x)+' 401v6','#77838a',2)+label(sx(x),432,String(x));
    }
    plot+=label(444,471,'平均车速（m/s）','middle','axis-label');
    if(!zoomed){
      const rule=get('rule'), rx=sx(rule.mean_speed_ms), ry=sy(rule.crash_rate_pct);
      plot+=path('M'+rx+' '+(ry-10)+'v-35h-34',ink,1.6);
      plot+=label(rx-42,ry-48,'规则策略','end','series-key',ink);
      plot+=label(rx-42,ry-20,rule.crashes+' / '+rule.n,'end','tick');
      plot+='<path d="M'+rx+' '+(ry-10)+'l10 10-10 10-10-10Z" fill="'+ink+'"/>';
    }
    const ids=zoomed?['0.5','0.25','0.1']:['1','0.5','0.25','0.1'];
    for (const [key,color,marker] of [['iqn',plainColor,dot],['mask',maskedColor,box]]) {
      const points=ids.map(a=>get(key,a));
      if(points.some(p=>sx(p.mean_speed_ms)<67||sx(p.mean_speed_ms)>822||sy(p.crash_rate_pct)<70||sy(p.crash_rate_pct)>401))throw Error('曲线超出了绘图范围。');
      plot+=path(points.map((p,i)=>(i?'L':'M')+sx(p.mean_speed_ms)+' '+sy(p.crash_rate_pct)).join(''),color,3.8,key==='mask'?'stroke-dasharray="10 6"':'');
      for (const p of points) {
        const x=sx(p.mean_speed_ms),y=sy(p.crash_rate_pct);
        if(p.setting===chosen)plot+='<circle cx="'+x+'" cy="'+y+'" r="13" stroke="'+color+'" fill="none" stroke-width="2.5"/>';
        plot+=marker(x,y,color);
      }
    }
    for(const a of ids) {
      const p=get('iqn',a),x=sx(p.mean_speed_ms),y=sy(p.crash_rate_pct);
      const left=a!=='1';
      const offset=zoomed?19:a==='0.25'?23:16;
      plot+=label(x+(left?-13:20),y-(left?offset:-4),zoomed||a==='1'?'α = '+a:a,left?'end':'start','series-key',plainColor);
    }
    slide.querySelector('svg').innerHTML=plot;
    for(const btn of slide.querySelectorAll('button[data-alpha]')) {
      const a=btn.dataset.alpha, plain=get('iqn',a), mask=get('mask',a);
      btn.setAttribute('aria-pressed',String(a===chosen));
      btn.setAttribute('aria-label','α 为 '+a+'，不用掩码碰撞 '+plain.crashes+' 个回合，测试时用掩码碰撞 '+mask.crashes+' 个回合');
      btn.innerHTML='<span>'+a+'</span><span>'+plain.crashes+'</span><span>'+mask.crashes+'</span>';
    }
    const plain=get('iqn',chosen),masked=get('mask',chosen);
    slide.querySelector('.risk-readout').innerHTML='<b>α = '+chosen+'</b> 时，两组的平均车速分别为 <b>'+fmt(plain.mean_speed_ms)+'</b> 和 <b>'+fmt(masked.mean_speed_ms)+'</b> m/s，碰撞率分别为 <b>'+percent(plain.crash_rate_pct)+'</b> 和 <b>'+percent(masked.crash_rate_pct)+'</b>。';
  }
  for (const slide of document.querySelectorAll('.speed-slide')) {
    const defaultAlpha='0.5';
    let panel=0,alpha=defaultAlpha,zoomed=false;
    const sets=slide.dataset.speed==='18'?[...scans,repeatPanel(window.iqnRepeat)]:scans;
    const swap=slide.querySelector('.speed-switch'), extra=slide.querySelector('.speed-alt');
    const tabs=slide.querySelectorAll('.speed-tabs button');
    function render() {
      const current=['原测试','复测','新模型复核'][panel];
      slide.querySelector('.display-split').textContent=current;
      tabs.forEach(btn=>btn.setAttribute('aria-pressed',String(+btn.dataset.panel===panel)));
      if(swap){
        const next=panel?'返回原测试':'查看复测';
        swap.setAttribute('aria-pressed',String(panel>0));
        swap.setAttribute('aria-label',next+'，当前为'+current);
        swap.setAttribute('aria-keyshortcuts','T');
        swap.querySelector('span').textContent=next;
      }
      if(slide.dataset.speed==='15')baselines(slide,sets[panel]);
      else if(slide.dataset.speed==='18')speedControl(slide,sets[panel]);
      else frontier(slide,sets[panel],alpha,zoomed);
    }
    function showExtra(active) {
      slide.classList.toggle('show-extra',active);
      extra.setAttribute('aria-pressed',String(active));
      extra.textContent=active?'返回正文图表':extra.dataset.label;
      slide.querySelector('.speed-extra').setAttribute('aria-hidden',String(!active));
      publish();
    }
    extra.addEventListener('click',()=>showExtra(!slide.classList.contains('show-extra')));
    function publish(){
      if(tabs.length)slide.dispatchEvent(new Event('panelchange',{bubbles:true}));
    }
    const select=i=>{panel=i;render();publish();};
    const next=()=>select((panel+1)%sets.length);
    swap?.addEventListener('click',next);
    tabs.forEach(btn=>btn.addEventListener('click',()=>select(+btn.dataset.panel)));
    slide.querySelectorAll('button[data-alpha]').forEach(btn=>btn.addEventListener('click',()=>{
      alpha=btn.dataset.alpha;
      if(alpha==='1')zoomed=false;
      render();
    }));
    slide.querySelector('.risk-zoom')?.addEventListener('click',()=>{
      zoomed=!zoomed;
      if(zoomed && alpha==='1')alpha=defaultAlpha;
      render();
    });
    slide.speedView={
      reset(){panel=0;zoomed=false;alpha=defaultAlpha;showExtra(false);render();},
      extra:showExtra, select, next
    };
    // Print the figures used in the talk, then return to the presenter's view.
    let saved;
    window.addEventListener('beforeprint',()=>{
      if(saved)return;
      saved={panel,alpha,zoomed,extra:slide.classList.contains('show-extra')};
      slide.speedView.reset();
    });
    window.addEventListener('afterprint',()=>{
      if(!saved)return;
      ({panel,alpha,zoomed}=saved);
      showExtra(saved.extra);render();publish();
      saved=null;
    });
    render();
  }
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||e.repeat||e.key.toLowerCase()!=='t')return;
    const slide=document.querySelector('.speed-slide.active:not(.show-extra),.speed-slide.active[data-speed=\"15\"]');
    if(slide){e.preventDefault();slide.speedView.next();}
  });
})();
