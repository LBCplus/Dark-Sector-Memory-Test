"use strict";
const lensing = (() => {
  const tau = 2*Math.PI;
  // The illustrative source and the ray-traced image share this brightness profile.
  function galaxy(a,b) {
    const r=Math.hypot(a,b*1.43);
    const arm=Math.cos(2*Math.atan2(1.43*b,a)-24*r);
    return Math.exp(-r*10)*(1.05+.58*arm)+1.9*Math.exp(-r*43);
  }

  function sky(canvas,beta) {
    const size=canvas.width, ctx=canvas.getContext("2d");
    const img=ctx.createImageData(size,size);
    for(let j=0,k=0;j<size;j++)for(let i=0;i<size;i++,k+=4){
      const x=((i+.5)/size-.5)*3.55, y=(.5-(j+.5)/size)*3.55;
      const r=Math.hypot(x,y);
      // Singular isothermal sphere in units of the Einstein radius.
      const f=r?1-1/r:0, light=galaxy(x*f,y*f-beta);
      const halo=Math.exp(-r*6);
      img.data[k]=11+147*light+143*halo;
      img.data[k+1]=22+267*light+84*halo;
      img.data[k+2]=36+314*light+36*halo;
      img.data[k+3]=255;
    }
    ctx.putImageData(img,0,0);
    ctx.setLineDash([3,6]);
    ctx.strokeStyle="#d4e8f562";
    ctx.beginPath();ctx.arc(size/2,size/2,size/3.55,0,tau);ctx.stroke();
    ctx.setLineDash([]);
  }

  function draw(ctx,w,h,time,angle,beta) {
    const unit=Math.min(h*.235,w*.143);
    const yaw=.30+.23*Math.sin(angle), tilt=.32*Math.sin(1.1*angle);
    const c=Math.cos(tilt),s=Math.sin(tilt);
    function project([x,y,z]){
      const r=c*y-s*z,d=s*y+c*z;
      return [w/2+x*w*.363+unit*d*Math.sin(yaw),
        h*.52-unit*(r+.15*d)+x*h*.072];
    }
    function point(p,r,style){
      ctx.fillStyle=style;
      ctx.beginPath();ctx.arc(...project(p),r,0,tau);ctx.fill();
    }
    function glow(p,r,col){
      const [x,y]=project(p), g=ctx.createRadialGradient(x,y,0,x,y,r);
      g.addColorStop(0,col+"cc");g.addColorStop(.16,col+"75");g.addColorStop(1,col+"00");
      point(p,r,g);
    }
    function path(points,col,width) {
      ctx.strokeStyle=col;ctx.lineWidth=width;ctx.beginPath();
      points.forEach((p,i)=>ctx[i?"lineTo":"moveTo"](...project(p)));
      ctx.stroke();
    }
    const observer=[1,0,0],source=[-1,2*beta,0];
    ctx.save();
    ctx.setLineDash([6,7]);
    path([[-1,0,0],observer],"#90b3cc68",1.5);
    path([source,observer],"#a8d8e175",1.5);
    ctx.setLineDash([]);
    for(let j=-8;j<=8;j++){
      const a=j*.21;
      path([[0,a,-1.68],[0,a,1.68]],"#7bdcd026",1);
      path([[0,-1.68,a],[0,1.68,a]],"#7bdcd026",1);
    }
    for(let r=.25;r<=1.6;r+=.25){
      path(Array.from({length:101},(_,i)=>[0,r*Math.cos(i*tau/100),r*Math.sin(i*tau/100)]),
        r===1?"#ffc786a8":"#edb17347",r===1?2:1);
    }
    ctx.globalCompositeOperation="lighter";
    glow([0,0,0],unit*1.18,"#bc6527");
    for(let i=0;i<68;i++){
      const r=1.34*((i+.5)/68)**1.5, a=i*2.4;
      const p=[0,r*Math.cos(a),r*Math.sin(a)];
      glow(p,unit*(.033+.13*(1-r/1.5)**3),"#ef9c52");
      point(p,unit*(.003+.012/(1+5*r)),"#fff2c2");
    }
    for(let j=0;j<2;j++)for(let i=0;i<430;i++){
      const r=.46*(i/430)**1.38,a=12*r+j*Math.PI+.38*Math.sin(i*43.5);
      point([-1,2*beta+r*Math.sin(a)/.715,r*Math.cos(a)*2],unit*.011,"#5fe2fa7a");
    }
    glow(source,unit*.45,"#58bdef");
    glow(observer,unit*.21,"#6df8ed");
    for(const sign of [-1,1]){
      const hit=[0,beta+sign,0];
      const points=[source,hit,observer];
      path(points,"#58cbfa23",unit*.083);
      path(points,"#9ee8ffac",Math.max(1.35,unit*.015));
      for(let k=0;k<3;k++){
        const u=((time*.36+k/3)%1)*2, j=Math.floor(u), t=u-j;
        const p=points[j].map((x,i)=>x+(points[j+1][i]-x)*t);
        glow(p,unit*.125,"#3bbaff");
        point(p,unit*.023,"#d6ffff");
      }
    }
    point(observer,unit*.04,"#bffff8");
    ctx.globalCompositeOperation="source-over";
    ctx.textAlign="center";
    ctx.fillStyle="#d4e5f3";
    ctx.font=Math.max(w*.015,Math.min(w*.028,h*.065))+"px system-ui";
    for(const [x,caption] of [[.137,"Source"],[.5,"Lens plane"],[.863,"Observer"]])
      ctx.fillText(caption,w*x,h*.98);
    ctx.restore();
  }
  return {draw,sky};
})();
