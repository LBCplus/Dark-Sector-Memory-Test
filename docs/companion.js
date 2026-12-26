"use strict";
const $ = id => document.getElementById(id);
const clamp = v => Math.max(0,Math.min(1,v));
const ease = v => (1-Math.cos(Math.PI*clamp(v)))/2;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const chapters = {
  center:{
    title:"A shift of three arcseconds",
    intro:"Move the window and its rotation center together. Watch how two teams rank the same six clusters.",
    steps:["Centered","−3″ y","+3″ x","+3″ y","−3″ x"],
    question:"How stable is the ranking?",
    explain:"Compare the centered view with the −3″ y shift. For Abell 370, CATS moves from second to first while Diego moves from third to fifth. The CATS scores for the top two clusters after this shift differ by less than 0.0003. Small changes can reorder a sample of six.",
    method:"Each peak shows the mean absolute difference between a filtered residual and its 180° rotation. The 150″ square moves by five pixels within a fixed 180″ field. Positive x points toward decreasing right ascension and positive y toward increasing declination. The asymmetry A divides the summed absolute mismatch by twice the summed absolute residual. The rankings sort A from largest to smallest. The correlation compares the two orderings across all six systems. Scores update only at the five published positions.",
    duration:4
  },
  boundary:{
    title:"Where the edges take over",
    intro:"Follow the CATS map through smoothing, subtraction and the weights that determine its horizontal first moment.",
    steps:["Convergence","Gaussian blur","Residual","Edge weights"],
    question:"Why does the interior cancel?",
    explain:"A centered, normalized blur preserves the first moment of an isolated interior feature. Subtracting the blur cancels that moment even when the feature is asymmetric. On this reflected grid, only the outer columns can influence the full-field horizontal moment. A different mask, crop or filter can change that result.",
    method:"The filter has a 12″ standard deviation and a four-sigma radius of 80 pixels. The final view multiplies the original convergence by the horizontal response w = x − Sᵀx. Its sum equals the signed moment of the residual, ΣxR. The interior weights vanish to numerical precision. Individual residuals there can still be large. The vertical calculation works the same way with rows. Transitions between panels are visual interpolations.",
    duration:4
  },
  lensing:{
    title:"From bent light to a lens map",
    intro:"Trace two light paths in an idealized lens, then compare independent reconstructions of the selected cluster.",
    steps:["Deflection","Alignment","Cluster maps","Map difference"],
    question:"Why compare two reconstructions?",
    explain:"Image positions and shapes constrain projected mass. Modeling teams can make different choices about the mass distribution and the lensing constraints. The last two views compare their public maps on one shared patch of sky. A difference between them is a measure of model dependence.",
    method:"The first two steps are schematic. A singular isothermal sphere has two image positions θ = β ± 1 for 0 < β < 1 in Einstein-radius units. The observer view traces a spiral source through this simplified lens. The dashed circle is the Einstein radius. Distances and angles are exaggerated. The final two steps use independently supplied CATS and Diego convergence maps. The difference surface averages the absolute pixel differences before display.",
    duration:5
  }
};
const teams=["cats","diego"];
const names=["CATS","Diego"];
const ctx=$("model").getContext("2d");
const data=window.DSMT;
const defaultAngle=.56;
let key, chapter, cluster, position=0, playing=false, start, camera=defaultAngle;
let lastPanel="", frame, lastTime=0, ratio=1;
const clock = s => "0:"+String(Math.floor(s)).padStart(2,"0");
const shortName = name => name.replace("Abell S","S").replace("Abell ","A").replace("MACS ","");
const labels = (a,b="") => {
  const html=a+b;
  if($("labels").innerHTML!==html)$("labels").innerHTML=html;
};
const caption=(name,version,description)=>
  '<div class="caption"><strong>'+name+'</strong> <span>'+version+'</span><p>'+description+'</p></div>';
function legend(label,range,signed=false){
  $("legend").innerHTML='<span>'+label+'</span>'+(range?
    '<span>'+(signed?"−"+range:0)+'</span><span class="ramp '+(signed?"signed":"")+'"></span><span>'+range+'</span>':"");
}
function panel(name,value,alt,chart,description){
  $("stat").innerHTML='<div class="kicker">'+name+'</div><strong>'+value+'</strong><small>'+alt+'</small>';
  $("chart").innerHTML=chart;
  $("finding").innerHTML=description;
}

function ranks(i,team) {
  return [...data.clusters].sort((a,b)=>b[team].scores[i]-a[team].scores[i]);
}
function rankPlot(i) {
  const [a,b]=teams.map(t=>ranks(i,t));
  const y=j=>32+j*26;
  const label=(x,j,name,side,color)=>'<text x="'+x+'" y="'+(y(j)+4)+'" text-anchor="'+side+'" fill="'+color+'">'+shortName(name)+'</text>';
  let plot='<svg role="img" aria-label="Asymmetry rankings from highest to lowest for CATS and Diego" viewBox="0 0 264 177" font-family="system-ui" font-size="12">';
  plot+='<g fill="#8ca7bf" font-size="10" letter-spacing="1"><text x="0" y="11">CATS</text><text x="264" y="11" text-anchor="end">DIEGO</text></g>';
  for(const c of a.filter(c=>c!==cluster).concat(cluster)){
    const l=a.indexOf(c),r=b.indexOf(c),on=c===cluster;
    const color=on?"#79ead6":"#97acbe";
    plot+=label(0,l,c.name,"start",color)+label(264,r,c.name,"end",color);
    plot+='<path d="M58 '+y(l)+' C115 '+y(l)+' 149 '+y(r)+' 206 '+y(r)+'" stroke="'+(on?color:"#4d677d")+'" fill="none" stroke-width="'+(on?2.6:1.2)+'"/>';
    plot+='<g fill="'+color+'"><circle cx="58" cy="'+y(l)+'" r="3"/><circle cx="206" cy="'+y(r)+'" r="3"/></g>';
  }
  return plot+"</svg>";
}
function profile(diff) {
  const traces = diff ? [cluster.difference] : teams.map(t=>cluster[t].field);
  const colors = ["#79ead6","#ffbe80"];
  let out='<svg role="img" aria-label="Horizontal profile across row 30 of the 60 by 60 display tiles" viewBox="0 0 264 150" font-family="system-ui" font-size="11">';
  traces.forEach((arr,i)=>{
    const values=relief.field(arr).subarray(29*60,30*60);
    const points=Array.from(values,(v,j)=>[12+j*4,113-80*v/(diff?3.1:4.6)].join(",")).join(" ");
    out+='<text x="'+(i*85+12)+'" y="14" fill="'+colors[i]+'">'+(diff?'Absolute difference':names[i])+'</text>';
    out+='<polyline points="'+points+'" fill="none" stroke="'+colors[i]+'" stroke-width="1.8"/>';
  });
  return out+'<path d="M12 33V113H248" fill="none" stroke="#58768b"/><g fill="#b4c9d9"><text x="18" y="38">'+(diff?"3.1":"4.6")+'</text><text x="0" y="116">0</text><text x="130" y="138" text-anchor="middle">Horizontal profile · row 30 of 60</text></g></svg>';
}
function weightPlot(){
  const points=data.weights.map((v,i)=>(i*.84+5).toFixed(2)+","+(68-v*3.3).toFixed(2)).join(" ");
  return '<svg role="img" aria-label="Response to a unit pixel by column. The central 140 columns have zero weight." viewBox="0 0 264 154" font-family="system-ui" font-size="11">'+
    '<rect x="5" y="8" width="67" height="120" fill="#ffb06319"/><rect x="190" y="8" width="67" height="120" fill="#79ead619"/>'+
    '<path d="M5 68H257 M72 8V128 M190 8V128" stroke="#486274" stroke-dasharray="3 4"/>'+
    '<polyline fill="none" stroke="#c7e8ec" stroke-width="2.1" points="'+points+'"/>'+
    '<g text-anchor="middle" fill="#a7bdcc"><text x="130" y="55">Zero weight</text><text x="39" y="26">− rim</text><text x="223" y="119">+ rim</text>'+
    '<text x="9" y="146">0</text><text x="72" y="146">80</text><text x="131" y="146">Column</text><text x="190" y="146">220</text><text x="252" y="146">299</text></g></svg>';
}

const boundaryStages=[
  ["field","Convergence","Full 180″ field","The lens model supplies a projected convergence value κ for each pixel on the common sky grid.",4.6],
  ["smooth","Gaussian blur","Reflected edges","The same blur acts on the entire field. It spreads narrow peaks and averages over neighboring pixels.",4.6],
  ["residual","Signed residual","Original minus blur","Teal peaks and amber depressions remain throughout the field. Each can be locally prominent even when the signed first moment cancels.",3.5],
  ["edge","Weighted convergence","Contribution to the x moment","The outer 80 columns on each side carry the weight. The flat interior shows why this statistic cannot independently identify a central wake.",24]
];
function report(i,moving) {
  const id=[key,cluster.name,i,moving].join("/");
  if(id===lastPanel)return;
  lastPanel=id;
  const pair=(describe)=>labels(...teams.map((t,k)=>caption(names[k],cluster[t].version,describe(t))));
  if(key==="center"){
    pair(t=>moving?"Moving window…":'A = <em>'+cluster[t].scores[i].toFixed(4)+'</em> · Rank '+(1+ranks(i,t).indexOf(cluster))+'/6');
    legend("180° mismatch · asinh","5.1");
    const rho=data.rho[i].toFixed(3);
    panel("Spearman rank agreement","ρ = "+rho,(moving?"Last position · ":"")+chapter.steps[i]+" · six clusters",rankPlot(i),
      "Rank 1 has the highest asymmetry. The highlighted line follows <strong>"+cluster.name+"</strong> across both teams.");
  }else if(key==="boundary"){
    const [,name,detail,explanation,max]=boundaryStages[i];
    labels(caption(name,"CATS "+cluster.cats.version,moving?"Changing view…":detail));
    legend(["Convergence κ","Smoothed κ","Residual","Weighted κ"][i]+" · asinh",max,i>=2);
    panel("Horizontal moment",cluster.cats.dx.toLocaleString("en-US",{maximumFractionDigits:2,minimumFractionDigits:2}),
      "Pixel-sum units · full 300 × 300 grid",weightPlot(),explanation);
  }else if(i<2){
    labels(caption("Idealized lens","SIMULATION","Two images of one distant source"));
    legend("Thin-lens geometry · schematic","");
    panel("Observer view",'<span id="beta"></span>',"Source offset in Einstein radii",
      '<canvas width="280" height="280" id="sky" role="img" aria-label="Ray-traced images of a simulated spiral source"></canvas>',
      i===0?"The rays bend at the lens plane. The observer sees two images on opposite sides of the lens.":"As the source approaches alignment, the images stretch into arcs along the Einstein ring.");
  }else if(i===2){
    pair(()=>cluster.name+" · 180″ field");
    legend("Convergence κ · asinh","4.6");
    panel("Frontier Fields","Two models","Shared 0.6″ pixels",profile(false),
      "These are public reconstructions of <strong>"+cluster.name+"</strong>. Both use the same sky coordinates and display scale. Compare the shapes of the peaks.");
  }else{
    labels(caption("Absolute difference",cluster.name,"CATS versus Diego · 180″ field"));
    legend("Absolute κ difference · asinh","3.1");
    panel("Model comparison","|Δκ|","Mean absolute difference per tile",profile(true),
      "Higher peaks mark locations where the two reconstructions differ more. The difference alone cannot identify which estimate is closer to the true mass distribution.");
  }
  $("model").classList.toggle("single",key==="boundary"||key==="lensing"&&i!==2);
  $("model").setAttribute("aria-label",cluster.name+" · "+$("labels").textContent);
  $("steps").querySelectorAll("button").forEach((b,j)=>b.setAttribute("aria-pressed",String(!moving&&i===j)));
  if(!moving)$("announcement").textContent=chapter.steps[i]+". "+$("labels").textContent+". "+$("stat").textContent;
}

const interpolate=(a,b,t)=>a.map((v,k)=>v+(b[k]-v)*t);
function mismatch(team,step,amount) {
  const values=relief.field(cluster[team].frames);
  const coord=5*clamp(amount), lo=Math.floor(coord), hi=Math.ceil(coord);
  const base=u=>u===0?0:(5*(step-1)+u)*1250;
  const patch=new Float32Array(2500);
  for(let j=0;j<1250;j++){
    const a=values[base(lo)+j],b=values[base(hi)+j];
    patch[j]=patch[2499-j]=a+(b-a)*(coord-lo);
  }
  return {n:50,values:patch,scale:5.1,offset:data.offsets[step].map(v=>v*amount/3)};
}
function fillSky(w,h){
  ctx.clearRect(0,0,w,h);
  let s=241;
  const rnd=()=>((s=16807*s%2147483647)/2147483647);
  ctx.fillStyle="#c1daf2";
  for(let i=0;i<330;i++){
    ctx.globalAlpha=.10+.42*rnd();
    const r=ratio*(.45+1.05*rnd());
    ctx.fillRect(rnd()*w,rnd()*h,r,r);
  }
  ctx.globalAlpha=1;
}
function render(){
  const duration=chapter.duration, last=chapter.steps.length-1;
  const part=position/duration;
  const i=Math.min(last,Math.floor(part)), next=Math.min(i+1,last);
  const phase=part-i;
  const mix=i===last||key==="lensing"||reduced.matches?0:ease((phase-.57)/.43);
  report(i,mix>0);
  const canvas=$("model"),rect=canvas.getBoundingClientRect();
  ratio=Math.min(2,window.devicePixelRatio);
  const w=Math.round(rect.width*ratio),h=Math.round(rect.height*ratio);
  if(!w||!h)return;
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  const angle=camera+(reduced.matches?0:.33*Math.sin(position*.47));
  fillSky(w,h);
  const show=(spec,j=0,count=1)=>relief.draw(ctx,j,{x:w/count*j,y:0,w:w/count,h},spec,angle);
  if(key==="center"){
    // Pass through the common origin between distinct directions.
    const returning=i>0&&mix<.5;
    const step=returning?i:next;
    const amount=i===0?mix:Math.abs(1-2*mix);
    teams.forEach((t,k)=>show(mismatch(t,step,amount),k,2));
  }else if(key==="boundary"){
    const a=boundaryStages[i],b=boundaryStages[next];
    const va=relief.field(cluster.cats[a[0]]),vb=relief.field(cluster.cats[b[0]]);
    show({n:60,values:mix?interpolate(va,vb,mix):va,scale:a[4]+(b[4]-a[4])*mix,
          signed:i>=2?1:i===1?mix:0,rim:i===3});
  }else if(i<2){
    const beta=.45-.41*ease((position-4)/5);
    lensing.draw(ctx,w,h,position,angle,beta);
    lensing.sky($("sky"),beta);
    $("beta").textContent="β = "+beta.toFixed(2);
  }else if(i===2){
    teams.forEach((t,k)=>show({n:60,values:relief.field(cluster[t].field),scale:4.6},k,2));
  }else show({n:60,values:relief.field(cluster.difference),scale:3.1});
  $("time").value=position;
  $("time").style.setProperty("--progress",100*position/total()+"%");
  $("time").setAttribute("aria-valuetext",clock(position)+" · "+chapter.steps[i]);
  $("timer").textContent=clock(position)+" / "+clock(total());
}
function total(){return chapter.steps.length*chapter.duration}
function pause(){
  playing=false;
  cancelAnimationFrame(frame);
  $("icon").textContent="▶";
  $("run-label").textContent=position>=total()?"Replay":"Play";
}
function tick(now){
  if(!playing)return;
  if(now-lastTime>=33){
    position=Math.min(total(),(now-start)/1000);
    lastTime=now;
    render();
  }
  if(position<total())frame=requestAnimationFrame(tick);
  else pause();
}
function seek(time){
  position=time;
  pause();
  render();
}
function openChapter(){
  key=location.hash.slice(1);
  if(!Object.hasOwn(chapters,key))key="center";
  chapter=chapters[key];
  document.querySelectorAll("nav a").forEach(a=>{
    if(a.hash==="#"+key)a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  for(const id of ["title","intro","question","explain","method"])$(id).textContent=chapter[id];
  $("steps").replaceChildren(...chapter.steps.map((name,i)=>{
    const button=document.createElement("button");
    button.textContent=name;
    button.onclick=()=>seek(key==="lensing"&&i===1?9:i*chapter.duration);
    return button;
  }));
  $("time").max=total();
  $("time").step=.01;
  camera=defaultAngle;
  seek(0);
}
function init(){
  for(const c of data.clusters)$("cluster").add(new Option(c.name,c.name));
  $("cluster").value="Abell 370";
  cluster=data.clusters[$("cluster").selectedIndex];
  $("cluster").onchange=()=>{
    cluster=data.clusters[$("cluster").selectedIndex];
    if(key==="lensing"&&position<10)seek(10);
    else render();
  };
  $("run").onclick=()=>{
    if(playing){pause();return}
    if(position===total())position=0;
    start=performance.now()-position*1000;
    playing=true;
    $("icon").textContent="Ⅱ";
    $("run-label").textContent="Pause";
    frame=requestAnimationFrame(tick);
  };
  $("time").oninput=e=>seek(+e.target.value);
  $("reset").onclick=()=>{camera=defaultAngle;seek(0)};
  $("left").onclick=()=>{camera-=Math.PI/8;render()};
  $("right").onclick=()=>{camera+=Math.PI/8;render()};
  const model=$("model");
  let down;
  model.onpointerdown=e=>{
    if(!e.isPrimary)return;
    model.setPointerCapture(e.pointerId);
    down={angle:camera,start:e.clientX};
  };
  model.onpointermove=e=>{
    if(!down||!model.hasPointerCapture(e.pointerId))return;
    camera=down.angle+(e.clientX-down.start)*.009;
    render();
  };
  model.onlostpointercapture=()=>{down=null};
  $("expand").hidden=!document.fullscreenEnabled;
  $("expand").onclick=async()=>{
    if(document.fullscreenElement)await document.exitFullscreen();
    else await $("viewer").requestFullscreen();
  };
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
  window.addEventListener("hashchange",openChapter);
  openChapter();
  new ResizeObserver(render).observe(model);
}
if(data&&window.ResizeObserver)init();
else $("error").hidden=false;
