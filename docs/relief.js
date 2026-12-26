"use strict";
const relief = (() => {
  const colors = [
    [[14,38,67],[27,82,125],[16,155,172],[68,219,197],[179,250,207],[255,225,154]],
    [[14,38,67],[105,58,80],[172,78,68],[226,116,64],[255,177,95],[255,229,161]]
  ];
  const palette = colors.map(stops => Array.from({length:256}, (_, k) => {
    const t = k / 255 * 5, i = Math.min(4, Math.floor(t));
    return stops[i].map((v, j) => v + (t - i) * (stops[i+1][j] - v));
  }));
  const layers = [];
  const decoded = new WeakMap();
  function field(array) {
    if (!decoded.has(array)) {
      const bytes = Uint8Array.from(atob(array[1]), a => a.charCodeAt(0));
      const raw = new DataView(bytes.buffer);
      const data = Float32Array.from({length:bytes.length/2}, (_,i) =>
        raw.getInt16(i*2, true) * array[0] / 32767);
      decoded.set(array, data);
    }
    return decoded.get(array);
  }

  // An orthographic height field with a per-pixel depth buffer for steep peaks.
  function draw(ctx, index, region, spec, angle) {
    const {x,y,w,h} = region;
    const {n,values,scale,offset=[0,0],signed=0,rim=false} = spec;
    const width=Math.round(w), height=Math.round(h);
    let layer=layers[index];
    if (!layer || layer.w!==width || layer.h!==height) {
      const canvas=document.createElement("canvas");
      canvas.width=width; canvas.height=height;
      const pen=canvas.getContext("2d");
      layer=layers[index]={w:width,h:height,canvas,pen,image:pen.createImageData(width,height),
        depth:new Float32Array(width*height),mesh:new Float32Array(60*60*5),tile:new Float32Array(3600)};
    }
    const {mesh,depth,image,tile}=layer;
    const pixels=image.data;
    pixels.fill(0);
    depth.fill(-Infinity);
    const side=Math.min(w*.665,h*(.918-.068*signed)), unit=side/60;
    const co=Math.cos(angle), si=Math.sin(angle), elev=.49;
    const originX=w/2, originY=h*.5 + side*.166*(1-signed);
    const lift=31-17*signed;
    const px=(a,b)=>originX+unit*(co*a-si*b);
    const py=(a,b,z=0)=>originY-unit*((si*a+co*b)*Math.sin(elev)+z*Math.cos(elev));
    const [dx,dy]=offset;
    ctx.save();
    ctx.translate(x,y);
    function line(points,color,weight,fill) {
      ctx.beginPath();
      points.forEach(([a,b],i)=>ctx[i?"lineTo":"moveTo"](px(a,b),py(a,b)));
      if (fill) {
        ctx.closePath();
        ctx.fillStyle=fill;
        ctx.fill();
      }
      ctx.strokeStyle=color;
      ctx.lineWidth=weight;
      ctx.stroke();
    }
    const box=(half,x,y)=>[[x-half,y-half],[x+half,y-half],[x+half,y+half],[x-half,y+half]];
    line(box(30,0,0),"#557893",1.45,"#101f32");
    for(let i=-25;i<=25;i+=5){
      line([[i,-30],[i,30]],"#29455f",1);
      line([[-30,i],[30,i]],"#29455f",1);
    }
    if(n===50){
      if(dx||dy){
        ctx.setLineDash([5,4]);
        line(box(25,0,0),"#c9d8e4",1.25,"#142d4180");
        ctx.setLineDash([]);
      }
      line(box(25,dx,dy),"#77e4df",2,"#164054");
    }
    const factor=1/Math.asinh(scale/.05);
    for(let k=0;k<n*n;k++) tile[k]=Math.asinh(values[k]/.05)*factor;
    for(let j=0,k=0;j<n;j++)for(let i=0;i<n;i++,k++){
      const a=i-(n-1)/2+dx,b=j-(n-1)/2+dy,z=tile[k]*lift;
      const da=(tile[k+(i<n-1?1:0)]-tile[k-(i?1:0)])*lift*.5;
      const db=(tile[k+(j<n-1?n:0)]-tile[k-(j? n:0)])*lift*.5;
      const light=(.48*da+.41*db+.76)/Math.hypot(1,da,db);
      mesh[5*k]=px(a,b);
      mesh[5*k+1]=py(a,b,z);
      mesh[5*k+2]=z*Math.sin(elev)-(si*a+co*b)*Math.cos(elev);
      mesh[5*k+3]=tile[k]*255;
      mesh[5*k+4]=.76+.43*light;
    }
    function triangle(a,b,c){
      const x0=mesh[a],y0=mesh[a+1],s=mesh[b]-x0,t=mesh[b+1]-y0;
      const u=mesh[c]-x0,v=mesh[c+1]-y0,det=s*v-t*u;
      if(Math.abs(det)<.0001)return;
      const firstX=Math.max(0,Math.ceil(x0+Math.min(0,s,u)));
      const lastX=Math.min(width-1,Math.floor(x0+Math.max(0,s,u)));
      const firstY=Math.max(0,Math.ceil(y0+Math.min(0,t,v)));
      const lastY=Math.min(height-1,Math.floor(y0+Math.max(0,t,v)));
      const p=v/det,r=-u/det,f=-t/det,g=s/det;
      for(let yy=firstY;yy<=lastY;yy++){
        let e=(firstX-x0)*p+(yy-y0)*r,l=(firstX-x0)*f+(yy-y0)*g;
        for(let xx=firstX,k=yy*width+xx;xx<=lastX;xx++,k++,e+=p,l+=f){
          const m=1-e-l;
          if(e<-.00001||l<-.00001||m<-.00001)continue;
          const d=mesh[a+2]*m+mesh[b+2]*e+mesh[c+2]*l;
          if(d<=depth[k])continue;
          depth[k]=d;
          const level=mesh[a+3]*m+mesh[b+3]*e+mesh[c+3]*l;
          const z=Math.min(255,Math.abs(level));
          const shade=mesh[a+4]*m+mesh[b+4]*e+mesh[c+4]*l;
          const color=palette[level<0?1:0][Math.round(z)];
          const contour=z>3&&Math.abs(z/14-Math.round(z/14))<.055;
          for(let ch=0;ch<3;ch++)pixels[4*k+ch]=color[ch]*shade+(contour?30:0);
          pixels[4*k+3]=255;
        }
      }
    }
    for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){
      const k=5*(j*n+i);
      triangle(k,k+5,k+5*n);
      triangle(k+5*n,k+5,k+5*n+5);
    }
    layer.pen.putImageData(image,0,0);
    ctx.drawImage(layer.canvas,0,0);
    if(rim){
      ctx.setLineDash([4,5]);
      for(const col of [-14,14]) line([[col,-30],[col,30]],"#b4e5ee88",1.1);
    }
    ctx.restore();
  }
  return {draw,field};
})();
