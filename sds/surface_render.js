// Orthographic triangle rasterizer. All four panels share a depth buffer.
const scales=[12,32,3,40];
const ramps=[
 [[33,84,158],[84,174,207],[249,248,237],[243,153,79],[178,37,54]],
 [[245,249,241],[150,218,202],[42,166,171],[45,103,165],[52,31,106]]
];
function render(obj,run,w,h,yaw,pitch,zoom,marks){
 const {xy,faces}=obj, n=run.h.length;
 const x=new Float32Array(n),y=new Float32Array(n),z=new Float32Array(n);
 const ca=Math.cos(yaw),sa=Math.sin(yaw), cb=Math.cos(pitch),sb=Math.sin(pitch);
 const scale=Math.min(w,h)*.445*zoom;
 for(let i=0;i<n;i++){
   const u=xy[2*i],v=xy[2*i+1],t=run.h[i],q=u*sa+t*ca;
   x[i]=(u*ca-t*sa)*scale+w/2;
   y[i]=(v*cb+q*sb)*scale+h/2;
   z[i]=(q*cb-v*sb)*scale;
 }
 const depth=new Float32Array(w*h).fill(-Infinity);
 const buffers=scales.map(()=>new Uint8ClampedArray(w*h*4));
 const values=scales.map(()=>new Float32Array(w*h).fill(NaN));
 for(let i=0;i<faces.length;i+=3){
   const a=faces[i],b=faces[i+1],c=faces[i+2];
   const ux=x[b]-x[a],uy=y[b]-y[a],uz=z[b]-z[a];
   const vx=x[c]-x[a],vy=y[c]-y[a],vz=z[c]-z[a];
   const nz=ux*vy-uy*vx,nx=uy*vz-uz*vy,ny=uz*vx-ux*vz;
   if(Math.abs(nz)<1e-7)continue;
   const light=.74+.26*Math.max(0,(-.38*nx-.42*ny+.82*nz)*Math.sign(nz)/Math.hypot(nx,ny,nz));
   const left=Math.max(0,Math.ceil(Math.min(x[a],x[b],x[c]))),right=Math.min(w-1,Math.max(x[a],x[b],x[c]));
   const top=Math.max(0,Math.ceil(Math.min(y[a],y[b],y[c]))),bottom=Math.min(h-1,Math.max(y[a],y[b],y[c]));
   for(let j=top;j<=bottom;j++)for(let l=left;l<=right;l++){
     const dx=l-x[a],dy=j-y[a],B=(dx*vy-dy*vx)/nz,C=(dy*ux-dx*uy)/nz,A=1-B-C;
     if(A<0||B<0||C<0)continue;
     const p=j*w+l,d=z[a]+B*uz+C*vz;
     if(d<=depth[p])continue;
     depth[p]=d;
     for(let m=0;m<4;m++){
       const f=run.fields[m],out=buffers[m],o=p*4;
       if(f[a]==null||f[b]==null||f[c]==null){
         values[m][p]=NaN;
         out[o]=191*light;out[o+1]=200*light;out[o+2]=210*light;
       }else{
         const val=A*f[a]+B*f[b]+C*f[c];
         values[m][p]=val;
         const ramp=ramps[+(m===1)],t=Math.max(0,Math.min(4,m===1?4*val/scales[m]:2+2*val/scales[m]));
         const k=Math.min(3,Math.floor(t)),frac=t-k;
         for(let ch=0;ch<3;ch++)out[o+ch]=light*((1-frac)*ramp[k][ch]+frac*ramp[k+1][ch]);
       }
       out[o+3]=255;
     }
   }
 }
 if(marks)for(const i of run.v){
   const u=Math.round(x[i]),v=Math.round(y[i]),r=Math.max(3,Math.round(w*.012));
   if(u<0||v<0||u>=w||v>=h||depth[v*w+u]>z[i]+2)continue;
   for(let j=Math.max(0,v-r);j<=Math.min(h-1,v+r);j++)
   for(let l=Math.max(0,u-r);l<=Math.min(w-1,u+r);l++){
     const d=Math.hypot(l-u,j-v)/r;
     if(d>1)continue;
     const color=d>.77||d<.43?[15,32,49,255]:[255,255,255,255];
     for(const out of buffers)out.set(color,(j*w+l)*4);
   }
 }
 return {buffers,values};
}
