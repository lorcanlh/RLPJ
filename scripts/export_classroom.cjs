// Optional offline PDF build and live-demo checks. Requires Node + Playwright Chromium.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const {execFileSync}=require('node:child_process');

const root=path.resolve(__dirname,'..');
const slides=path.join(root,'slides');
const python=process.env.PYTHON || (fs.existsSync(path.join(root,'.venv/bin/python')) ?
    path.join(root,'.venv/bin/python') : 'python3');
const file=name=>path.join(slides,name);
const load=async (page,name)=>{
  await page.goto(pathToFileURL(file(name)).href);
  await page.evaluate(()=>document.fonts.ready);
};
const print=async (page,name,count)=>{
  await page.pdf({path:file(name),printBackground:true,preferCSSPageSize:true});
  const n=execFileSync(python,['-c','import pymupdf,sys;print(len(pymupdf.open(sys.argv[1])))',file(name)],{encoding:'utf8'});
  assert.equal(Number(n), count, name);
};
const build=name=>execFileSync(python,[path.join(__dirname,name)],{cwd:root,stdio:'inherit'});

// A long caption must not push the grid away from a stationary pointer.
async function checkPoints(deck,seed){
  const mismatch=await deck.evaluate(seed=>{
    const panel=document.querySelector('.active .exp-dark');
    const plots=[...panel.querySelectorAll('svg.exp-points')];
    const header=panel.querySelector('.pair-reading');
    const start=plots[0].getBoundingClientRect();
    for(let i=0;i<300;i++){
      const x=Math.floor(i/100)*157+14*(i%10)+7;
      const y=Math.floor((i%100)/10)*14+7;
      plots[0].dispatchEvent(new PointerEvent('pointermove',{
        clientX:start.x+x*start.width/454,clientY:start.y+y*start.height/140,pointerType:'mouse',
      }));
      const name='测试种子 '+(seed+i%100);
      const training='训练种子 '+Math.floor(i/100);
      const current=plots[0].getBoundingClientRect();
      if(!header.innerText.includes(name)||!header.innerText.includes(training)||
         Math.abs(current.top-start.top)>1||Math.abs(current.left-start.left)>1){
        return {i,name,training,actual:header.innerText,offset:current.top-start.top};
      }
    }
    plots[0].dispatchEvent(new PointerEvent('pointerleave'));
    return null;
  },seed);
  assert.equal(mismatch,null,JSON.stringify(mismatch));
}

// The panel sits on top of the replay. Check its own edges as well as the
// slide edges, since light text can otherwise extend onto the page background.
async function verifyInferencePanel(deck){
  const issues=await deck.locator('.iq-lab').evaluate(lab=>{
    const edge=lab.getBoundingClientRect();
    const scale=edge.width/lab.offsetWidth;
    const problems=[];
    for(const child of lab.querySelectorAll('.iq-header,.iq-main,.iq-bottom,.iq-input,.iq-output,#iq-diff,.iq-choices')){
      const box=child.getBoundingClientRect();
      if(box.top<edge.top+8*scale||box.bottom>edge.bottom-8*scale||
         box.left<edge.left||box.right>edge.right||child.scrollWidth>child.clientWidth+1||
         child.scrollHeight>child.clientHeight+1)problems.push(child.id||child.className);
    }
    return problems;
  });
  assert.deepEqual(issues,[],'单步推理画面中有文字或控件越界 '+issues.join(', '));
}

// Test the same path available to the lecturer with a mouse or touchscreen.
async function checkLectureButtons(page){
  const turn=async(n,total=27)=>{
    await page.waitForFunction(n=>location.hash==='#'+n,n);
    assert.equal(await page.textContent('#tool-count'),String(n).padStart(2,'0')+' / '+total);
    assert.equal(await page.isDisabled('#btn-prev'),n===1);
    assert.equal(await page.isDisabled('#btn-next'),n===total);
  };
  const jump=async n=>{
    await page.click('#btn-toc');
    await page.locator('#toc-list .item').nth(n-1).click();
    await turn(n);
  };
  await turn(1);
  await page.click('#btn-next');await turn(2);
  await page.click('#btn-prev');await turn(1);
  if(await page.evaluate(()=>document.fullscreenEnabled)){
    await page.click('#btn-full');
    await page.waitForFunction(()=>document.fullscreenElement&&document.querySelector('#btn-full').getAttribute('aria-pressed')==='true');
    await page.click('#btn-full');
    await page.waitForFunction(()=>!document.fullscreenElement&&document.querySelector('#btn-full').getAttribute('aria-pressed')==='false');
  }
  await jump(17);
  for(const [sample,seed] of [['second','20016'],['first','20002'],['all',null]]){
    const chosen=page.locator('button[data-pair="'+sample+'"]');
    await chosen.click();
    assert.equal(await chosen.getAttribute('aria-pressed'),'true');
    if(seed)assert((await page.textContent('.active .pair-reading')).includes(seed));
    else assert.equal(await page.locator('.active .exp-pair-panel.reading').count(),0);
  }
  await page.click('.active .retest-btn');
  await page.click('button[data-pair="first"]');
  assert((await page.textContent('.active .pair-reading')).includes('30003'));
  await jump(18);
  for(const i of [2,0,1,2]){
    const tabs=page.locator('.active .speed-tabs button');
    await tabs.nth(i).click();
    assert.equal(await tabs.nth(i).getAttribute('aria-pressed'),'true');
    assert.equal(await page.locator('.active .speed-tabs [aria-pressed=true]').count(),1);
    assert.equal(await page.textContent('.active .display-split'),['原测试','复测','新模型复核'][i]);
  }
  // A user may export a PDF after exploring the non-default panels.
  for(const n of [18,19,15]){
    if(n!==18){
      await jump(n);
      await page.click('.active .speed-switch');
    }
    if(n===19){
      await page.click('.active button[data-alpha="0.1"]');
      await page.click('.active .risk-zoom');
    }else{
      await page.click('.active .speed-alt');
      if(n===15){
        assert((await page.textContent('.active .ppo-example')).includes('30000'));
        assert((await page.textContent('.active .ppo-example .pick')).includes('48.17%'));
        await page.click('.active .speed-switch');
        assert((await page.textContent('.active .ppo-example')).includes('20000'));
        assert((await page.textContent('.active .ppo-example .pick')).includes('48.01%'));
        await page.click('.active .speed-switch');
      }
    }
    const state=()=>page.evaluate(()=>{
      const el=document.querySelector('.speed-slide.active');
      return [el.querySelector('.display-split').textContent,el.classList.contains('show-extra'),
        el.querySelector('button[data-alpha][aria-pressed=true]')?.dataset.alpha||'',
        el.querySelector('.risk-zoom')?.getAttribute('aria-pressed')==='true'];
    });
    const previous=await state();
    await page.evaluate(()=>window.dispatchEvent(new Event('beforeprint')));
    assert.deepEqual(await state(),['原测试',false,n===19?'0.5':'',false]);
    await page.evaluate(()=>window.dispatchEvent(new Event('afterprint')));
    assert.deepEqual(await state(),previous);
  }
  await jump(24);
  await page.click('.active .anim-focus');
  assert.equal(await page.evaluate(()=>animFrame()),3);
  await page.click('#btn-next');await turn(25);
  await page.click('.iq-toggle');
  assert.equal(await page.textContent('#iq-choice'),'向右换道');
  await page.click('#iq-swap');
  assert.equal(await page.textContent('#iq-choice'),'减速');
  await page.click('.iq-return');
  await page.click('#btn-next');await turn(26);
  await page.click('.active .anim-focus');
  assert.equal(await page.evaluate(()=>animFrame()),7);
  await page.click('.active .anim-distance');
  assert.equal(await page.evaluate(()=>animFrame()),34);
  await page.click('#btn-next');await turn(27);
  await page.click('#btn-more');await page.click('#btn-questions');await turn(28,40);
  await page.click('#btn-next');await turn(29,40);
  await page.click('#btn-more');await page.click('#btn-core');await turn(27);
  await jump(1);
}

// Follow the marked places in the spoken text, using the lecturer's window only.
async function checkSpeechCues(deck,notes,goTo){
  for(const [slide,keys] of [[17,'KKKT'],[24,'K'],[25,'KRRK'],[26,'KJ']]){
    await goTo(slide);
    const cues=notes.locator('.current .speech .cue-key');
    assert.equal(await cues.evaluateAll(buttons=>buttons.map(b=>b.dataset.key).join('')),keys);
    for(let step=0;step<keys.length;step++){
      await cues.nth(step).click();
      if(slide===17){
        await deck.waitForFunction(i=>{
          const panel=document.querySelector('.active .exp-pair-panel');
          const reading=panel.classList.contains('reading');
          if(i<2)return reading&&panel.querySelector('.pair-reading').textContent.includes(['20002','20016'][i]);
          return !reading&&document.querySelector('.retest-btn').getAttribute('aria-pressed')===String(i===3);
        },step);
      }else if(keys[step]==='R'){
        await deck.waitForFunction(action=>!document.querySelector('.iq-lab').hidden&&
          document.querySelector('#iq-choice').textContent===action,step===1?'向右换道':'减速');
      }else{
        const frame=slide===24?3:slide===25?1:step===0?7:34;
        await deck.waitForFunction(f=>animFrame()===f&&!animPlaying()&&document.querySelector('.iq-lab').hidden,frame);
      }
    }
  }
  await goTo(17);
  assert.equal(await deck.locator('.retest-btn').getAttribute('aria-pressed'),'false');
}

async function checkQuestions(deck,notes){
  const waitForSlide=async n=>{
    await deck.waitForFunction(n=>location.hash==='#'+n && slideCount()===(n>27?40:27),n);
    await notes.waitForFunction(n=>projected===n,n);
  };
  await deck.keyboard.press('ArrowRight');
  await waitForSlide(27);
  await deck.click('.final [data-qa-menu]');
  await waitForSlide(28);
  const buttons=deck.locator('.qa-columns button');
  const sources=[5,8,9,15,22,20,12,13,17,17,18,25];
  assert.equal(await buttons.count(),sources.length);
  for(const [i,source] of sources.entries()){
    const page=29+i;
    await buttons.nth(i).click();
    await waitForSlide(page);
    assert.equal(await deck.locator('.slide.active .pageno-top').textContent(),String(page));
    assert.equal(await notes.locator('.current .qa.on-screen').getAttribute('data-answer'),String(page));
    const fits=await deck.locator('.slide.active').evaluate(s=>{
      const slide=s.getBoundingClientRect(), links=s.querySelector('.qa-links').getBoundingClientRect();
      return links.bottom<=slide.bottom-slide.height*.055&&links.right<=slide.right;
    });
    assert(fits,'答疑页 '+page+' 的按钮超出投影区域');
    await deck.click('.active .qa-source');
    await waitForSlide(source);
    assert.equal(await notes.inputValue('#jump'),i<6?'28':'29');
    if(source===18)assert.equal(await deck.locator('.active .speed-extra').isVisible(),true);
    if(source===22)assert.equal(await deck.locator('.mc-tabs button').nth(2).getAttribute('aria-pressed'),'true');
    if(source===25){
      assert.equal(await deck.locator('#iq-choice').textContent(),'向右换道');
      await verifyInferencePanel(deck);
    }
    await deck.click('#qa-return');
    await waitForSlide(28);
    assert.equal(await buttons.nth(i).evaluate(b=>b.classList.contains('was-open')),true);
  }
  assert.deepEqual(await deck.locator('.qa-dots').evaluateAll(groups=>groups.map(g=>
    [g.querySelectorAll('circle').length,g.querySelectorAll('rect').length])),[[300,0],[298,2]]);
  await deck.keyboard.press('q');
  assert(await buttons.last().evaluate(b=>b===document.activeElement));
  await deck.keyboard.press('ArrowLeft');
  for(let i=0;i<5;i++)await deck.keyboard.press('ArrowUp');
  assert(await buttons.first().evaluate(b=>b===document.activeElement));
  await deck.keyboard.press('ArrowRight');
  await deck.keyboard.press('Enter');
  await waitForSlide(35);
  await deck.keyboard.press('q');
  await waitForSlide(28);
  await buttons.nth(4).click();
  await waitForSlide(33);
  await deck.click('.active [data-qa-menu]');
  await waitForSlide(28);
  await deck.click('.qa-hub [data-qa-home]');
  await waitForSlide(27);
  assert.equal(await notes.inputValue('#jump'),'27');
  await notes.keyboard.press('q');
  await waitForSlide(28);
  await buttons.last().click();
  await waitForSlide(40);
  await notes.click('#qa-menu');
  await waitForSlide(28);
  await notes.keyboard.press('c');
  await waitForSlide(27);
}

// Capture the states a reader can reach with T, K and R. The printed pages
// intentionally keep the default data and the selected replay frames.
async function preview(deck,goTo){
  const shots=[];
  await deck.setViewportSize({width:1680,height:945});
  for(const [n,keys] of [[1,[]],[17,['t','k']],[19,[]],[25,['k','r','r']]]){
    await goTo(n);
    for(const key of keys)await deck.keyboard.press(key);
    await deck.evaluate(async()=>{
      await document.fonts.ready;
      const images=[...document.querySelectorAll('.active img')].filter(img=>img.src&&img.offsetWidth);
      await Promise.all(images.map(img=>img.decode()));
    });
    if(n===17)assert.match(await deck.locator('.active .pair-reading').textContent(),/30003/);
    if(n===25){
      assert.equal(await deck.locator('#iq-choice').textContent(),'减速');
      await verifyInferencePanel(deck);
    }
    shots.push((await deck.screenshot({animations:'disabled'})).toString('base64'));
  }
  const jpg=await deck.evaluate(async images=>{
    const canvas=document.createElement('canvas');
    canvas.width=1696;canvas.height=962;
    const ctx=canvas.getContext('2d');
    ctx.fillStyle='#cfcdc6';ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.imageSmoothingQuality='high';
    for(const [i,src] of images.entries()){
      const im=new Image();im.src='data:image/png;base64,'+src;
      await im.decode();
      ctx.drawImage(im,4+848*(i%2),4+481*Math.floor(i/2),840,473);
    }
    return canvas.toDataURL('image/jpeg',.95).split(',')[1];
  },shots);
  const assets=path.join(root,'docs','assets');
  fs.mkdirSync(assets,{recursive:true});
  fs.writeFileSync(path.join(assets,'preview.jpg'),Buffer.from(jpg,'base64'));
}

(async()=>{
  build('build_standalone.py');
  const browser=await chromium.launch();
  const errors=[];
  try{
    const context=await browser.newContext({offline:true,viewport:{width:1600,height:900},reducedMotion:'reduce'});
    context.on('page',p=>p.on('pageerror',err=>errors.push(err.message)));
    context.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
    const page=await context.newPage();
    page.setDefaultTimeout(15000);
    await load(page,'standalone.html');
    await page.waitForFunction(()=>window.slidesReady && window.riskRetest);
    assert.equal(await page.evaluate(()=>slideCount()),27);
    assert.equal(await page.locator('.katex-error').count(),0);
    await print(page,'classroom_slides.pdf',27);
    await checkLectureButtons(page);
    build('build_speaker_notes.py');
    await load(page,'speaker_notes.html');
    // A4 content area after 14 mm side and 12 mm top/bottom margins.
    await page.setViewportSize({width:688,height:1032});
    await page.emulateMedia({media:'print'});
    await page.evaluate(()=>Promise.all(Array.from(document.images).filter(i=>i.src).map(i=>i.decode())));
    const overflow=await page.evaluate(()=>Array.from(document.querySelectorAll('main>article,main>aside'))
      .map((el,i)=>[i,el.scrollHeight-el.clientHeight,el.lastElementChild.getBoundingClientRect().bottom-el.getBoundingClientRect().bottom])
      .filter(([,scroll,edge])=>scroll>2||edge>2));
    assert.deepEqual(overflow,[]);
    await print(page,'speaker_notes.pdf',16);
    await page.setViewportSize({width:1280,height:720});
    await page.emulateMedia({media:'screen'});
    assert.equal(await page.locator('.speech .cue-key:enabled').count(),11);
    await page.selectOption('#jump','17');
    await page.click('.current .speech [data-cue="sample2"]');
    assert.equal(await page.isVisible('#assist'),true);
    await page.click('#assist button:not(#assist-link)');
    await page.selectOption('#jump','1');
    const obscured=await page.evaluate(async()=>{
      await document.fonts.ready;
      const problems=[];
      for(let i=0;i<pages.length;i++){
        go(i,false);
        const visible=pages[i].getBoundingClientRect();
        if(visible.bottom>document.querySelector('footer').getBoundingClientRect().top+1||
           document.documentElement.scrollWidth>innerWidth)problems.push(i);
      }
      go(1,false);
      return problems;
    });
    assert.deepEqual(obscured,[],'讲稿部分内容被底栏遮挡或超出窗口');
    const popup=page.waitForEvent('popup');
    await page.click('#link');
    const deck=await popup;
    await page.waitForFunction(()=>linked);
    const goTo=async n=>{
      await page.selectOption('#jump',String(n));
      await deck.waitForFunction(n=>location.hash==='#'+n,n);
    };
    await goTo(17);
    // The index can be opened during the talk and closed at the original slide.
    await deck.keyboard.press('o');
    await deck.click('#toc-extra');
    await deck.waitForFunction(()=>location.hash==='#28' && slideCount()===40);
    await page.waitForFunction(()=>projected===28 && pos===28);
    await deck.keyboard.press('c');
    await deck.waitForFunction(()=>location.hash==='#17' && slideCount()===27);
    await page.waitForFunction(()=>projected===17 && pos===17);
    await deck.keyboard.type('40');
    await deck.keyboard.press('Enter');
    await deck.waitForFunction(()=>location.hash==='#40' && slideCount()===40);
    await page.waitForFunction(()=>projected===40 && pos===29);
    await goTo(18);
    assert.equal(await deck.evaluate(()=>slideCount()),27);
    for(const n of [15,18,19]){
      await goTo(n);
      const active=deck.locator('.speed-slide.active');
      assert.equal(await active.locator('.display-split').textContent(),'原测试');
      if(n===19)assert.equal(await active.locator('button[data-alpha="0.5"]').getAttribute('aria-pressed'),'true');
      const prompts=page.locator('.rehearse:visible');
      assert.equal(await prompts.count(),n===18?3:1);
      for(const item of await prompts.all()){
        await item.locator('summary').click();
        await page.waitForFunction(el=>el.open&&el.getBoundingClientRect().bottom<=document.querySelector('footer').getBoundingClientRect().top+1,await item.elementHandle());
        assert.equal(await active.locator('.display-split').textContent(),'原测试');
        await item.locator('summary').click();
      }
      if(n===18){
        await active.locator('button[data-panel="2"]').click();
        await page.waitForFunction(()=>document.querySelector('#panels button:last-child').getAttribute('aria-pressed')==='true');
      }
      await page.click(n===18?'#panels button:nth-child(2)':'#retest button');
      await deck.waitForFunction(()=>document.querySelector('.speed-slide.active .display-split')?.textContent==='复测');
      await page.click('#supplement');
      await active.locator('.speed-extra').waitFor({state:'visible'});
      assert.equal(await active.locator('.speed-default').isVisible(),false);
      await page.click('#supplement');
      await active.locator('.speed-default').waitFor({state:'visible'});
      if(n===18){
        await page.click('#panels button:last-child');
        await deck.waitForFunction(()=>document.querySelector('.speed-slide.active .display-split')?.textContent==='新模型复核');
        const repeated=await deck.evaluate(()=>{
          const control=document.querySelector('.speed-slide.active .speed-rows');
          const rates=[...control.querySelectorAll('div>b:last-child')].map(el=>el.textContent);
          const c=window.iqnRepeat.comparison;
          return [rates,[100*window.iqnRepeat.unmodified_crashes/c.n,c.matched_crash_pct,c.target_crash_pct].map(v=>v.toFixed(2)+'%')];
        });
        assert.deepEqual(repeated[0],repeated[1]);
      }
      if(n===19){
        const zoom=active.locator('.risk-zoom');
        await zoom.click();
        assert.equal(await zoom.getAttribute('aria-pressed'),'true');
        assert.equal(await active.locator('.risk-plot svg .series-key').count(),5);
        await active.locator('button[data-alpha="0.1"]').click();
        assert.equal(await zoom.getAttribute('aria-pressed'),'true');
        await active.locator('button[data-alpha="1"]').click();
        assert.equal(await zoom.getAttribute('aria-pressed'),'false');
        assert.equal(await active.locator('.risk-plot svg .series-key').count(),7);
        for(const a of ['1','0.5','0.1','0.25']){
          const marker=active.locator('button[data-alpha="'+a+'"]');
          await marker.click();
          assert.equal(await marker.getAttribute('aria-pressed'),'true');
          assert((await active.locator('.risk-readout').textContent()).includes('α = '+a+' '));
        }
      }
      await page.click(n===18?'#panels button:first-child':'#retest button');
      await deck.waitForFunction(()=>document.querySelector('.speed-slide.active .display-split')?.textContent==='原测试');
    }
    await goTo(20);
    await checkPoints(deck,20000);
    await goTo(17);
    await checkPoints(deck,20000);
    const showExample=async(seed, expected)=>{
      await page.click('#pairExample');
      await deck.waitForFunction(({seed,expected})=>{
        const panel=document.querySelector('.active .exp-pair-panel');
        return panel.classList.contains('reading') && panel.querySelector('.pair-reading').textContent.includes(seed)
          && [...panel.querySelectorAll('.exp-series')].every((el,i)=>el.textContent.includes(expected[i]));
      },{seed,expected});
    };
    await showExample('20002',['加速','减速']);
    await showExample('20016',['向右换道','向左换道']);
    await deck.keyboard.press('k');
    await deck.waitForFunction(()=>!document.querySelector('.exp-pair-panel.reading'));
    for(const idx of [1,0]){
      await page.click('#retest button');
      await deck.waitForFunction(idx=>document.querySelector('.retest-btn').getAttribute('aria-pressed')===String(!!idx),idx);
      const ok=await deck.evaluate(idx=>{
        const data=window.riskRetest[idx], points=document.querySelectorAll('.active .exp-points');
        return points.length===2 && Array.from(points).every((svg,j)=>{
          const times=svg.dataset.times.split(',').map(Number);
          const rectangles=svg.querySelectorAll('path')[1].getAttribute('d').split('M').length-1;
          return times.length===300 && times.every((v,i)=>data.times[j][i]===v) &&
            rectangles===times.filter(v=>v<0).length;
        });
      },idx);
      assert(ok);
      if(idx===1){
        await checkPoints(deck,30000);
        await showExample('30003',['加速','保持']);
      }
      else assert.equal(await deck.locator('.exp-pair-panel.reading').count(),0);
    }
    await goTo(22);
    for(const index of [2,1,0]){
      await page.locator('#panels button').nth(index).click();
      await page.waitForFunction(index=>document.querySelectorAll('#panels button')[index].getAttribute('aria-pressed')==='true',index);
      if(index===2){
        await page.selectOption('#jump','28');
        assert.equal(await page.locator('#panels button').nth(index).getAttribute('aria-pressed'),'true');
        assert.equal(await deck.evaluate(()=>location.hash),'#22');
        await goTo(22);
      }
      await deck.waitForFunction(index=>document.querySelectorAll('.mc-tabs button')[index].getAttribute('aria-pressed')==='true',index);
      const correct=await deck.evaluate(index=>{
        const data=window.riskComparison[index];
        return [...document.querySelectorAll('.mc-cell')].every((cell,i)=>
          Number(cell.querySelector('strong').textContent)===data.counts[i] &&
          parseFloat(cell.querySelector('small').textContent)===data.speeds[i]);
      },index);
      assert(correct);
    }
    for(const [n,frame] of [[24,3],[25,1],[26,7]]){
      await goTo(n);
      await page.click('#remote button:first-child');
      await deck.waitForFunction(i=>animFrame()===i&&!animPlaying(),frame);
      if(n===25){
        for(const act of ['向右换道','减速']){
          await page.click('#risk');
          await deck.waitForFunction(act=>!document.querySelector('.iq-lab').hidden &&
              document.querySelector('#iq-choice').textContent===act,act);
          await verifyInferencePanel(deck);
        }
        await page.click('#remote button:first-child');
        await deck.waitForFunction(()=>document.querySelector('.iq-lab').hidden);
      }
      if(n===26){
        await page.click('#extra');
        await deck.waitForFunction(()=>animFrame()===34);
      }
    }
    await checkSpeechCues(deck,page,goTo);
    // A labelled cue is a direct destination, independent of the previous selection.
    await goTo(17);
    for(const seed of ['20016','20002','20016']){
      await page.click('.current .speech [data-cue="'+(seed==='20016'?'sample2':'sample1')+'"]');
      await deck.waitForFunction(seed=>document.querySelector('.active .pair-reading').textContent.includes(seed),seed);
    }
    await goTo(25);
    await page.click('.current .speech [data-cue="alpha23"]');
    await deck.waitForFunction(()=>!document.querySelector('.iq-lab').hidden && document.querySelector('#iq-choice').textContent==='减速');
    await page.click('.current .speech [data-cue="infer"]');
    await deck.waitForFunction(()=>document.querySelector('#iq-choice').textContent==='向右换道');
    await deck.click('#iq-next');
    await page.click('.current .speech [data-cue="alpha23"]');
    await deck.waitForFunction(()=>document.querySelector('#iq-range').value==='23');
    assert.equal(await deck.textContent('#iq-step'),'第 3 / 40 步');
    await goTo(27);
    await checkQuestions(deck,page);
    let count=0;
    for(const notesPage of [28,29]){
      await page.selectOption('#jump',String(notesPage));
      const refs=await page.locator('.questions.current .qa-ref').all();
      for(const ref of refs){
        const dest=Number(await ref.getAttribute('data-page'));
        await ref.click();
        await deck.waitForFunction(n=>location.hash==='#'+n,dest);
        await page.waitForFunction(n=>projected===n,dest);
        assert.equal(await page.inputValue('#jump'),String(notesPage));
        count++;
        if(dest===25){
          await page.keyboard.press('r');
          await deck.waitForFunction(()=>!document.querySelector('.iq-lab').hidden);
          await page.keyboard.press('k');
          await deck.waitForFunction(()=>document.querySelector('.iq-lab').hidden);
        }
      }
      await page.click('#qa-back');
      await deck.waitForFunction(()=>location.hash==='#27' && slideCount()===27);
      await page.waitForFunction(()=>projected===27);
    }
    assert.equal(count,24);
    await preview(deck,goTo);
    await deck.close();
    assert.deepEqual(errors,[]);
    console.log('Verified 27 slide pages, 16 notes pages, 11 inline cues, all 12 index entries and return links, 24 Q&A references, linked data buttons, print restoration and all three offline demos.');
  }finally{
    await browser.close();
  }
})().catch(err=>{console.error(err);process.exitCode=1});
