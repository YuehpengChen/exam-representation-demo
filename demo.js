"use strict";
const series = ["Body mass index (kg/m²)", "Waist circumference (cm)", "Pulse (beats/min)", "Fictional assay (arbitrary units)"];
const vector = (n, f) => Array.from({length:n}, (_,i)=>f(i));
const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
function random(seed) {
  return () => {seed=(Math.imul(1664525,seed)+1013904223)>>>0; return seed/4294967296;};
}
function samples(n,seed) {
  const r=random(seed), u=()=>2*r()-1;
  return vector(n,()=>{const a=u(), b=u();
    return [24+4*a+0.45*u(),83+8*a+2*b+u(),71+8*b+1.8*u(),15+4*a*b+1.2*a+0.5*u()];});
}
const train=samples(256,937), test=samples(96,721);
const mu=vector(4,j=>train.reduce((s,v)=>s+v[j],0)/train.length);
const sd=vector(4,j=>Math.sqrt(train.reduce((s,v)=>s+(v[j]-mu[j])**2,0)/train.length));
const scale = v=>v.map((x,j)=>(x-mu[j])/sd[j]);
const raw = v=>v.map((x,j)=>x*sd[j]+mu[j]);
const X=train.map(scale);
function pca(k) {
  const cov=vector(4,i=>vector(4,j=>X.reduce((s,x)=>s+x[i]*x[j],0)/X.length));
  const basis=[];
  for(let h=0;h<k;h++) {
    let q=vector(4,i=>1/(1+i+h));
    for(let t=0;t<160;t++){const v=cov.map(row=>dot(row,q)), norm=Math.hypot(...v);q=v.map(x=>x/norm);}
    basis.push(q); const value=dot(q,cov.map(row=>dot(row,q)));
    for(let i=0;i<4;i++)for(let j=0;j<4;j++)cov[i][j]-=value*q[i]*q[j];
  }
  return x=>{const z=basis.map(q=>dot(q,x));return vector(4,j=>basis.reduce((s,q,h)=>s+z[h]*q[j],0));};
}
function autoencoder(k) {
  const r=random(312+k), weights=(m,n)=>vector(m,()=>vector(n,()=>0.5*(2*r()-1)));
  const W=weights(k,4), V=weights(4,k), b=vector(k,()=>0), c=vector(4,()=>0);
  const forward=x=>{const z=W.map((w,h)=>Math.tanh(dot(w,x)+b[h]));return [z,V.map((v,j)=>dot(v,z)+c[j])];};
  for(let epoch=0;epoch<90;epoch++) {
    const eta=0.014/(1+epoch/35);
    for(let i=0;i<X.length;i++){
      const x=X[(i*73+epoch*19)%X.length], [z,y]=forward(x), e=y.map((v,j)=>v-x[j]);
      const dz=z.map((v,h)=>(1-v*v)*e.reduce((s,g,j)=>s+g*V[j][h],0));
      for(let j=0;j<4;j++){c[j]-=eta*e[j];for(let h=0;h<k;h++)V[j][h]-=eta*e[j]*z[h];}
      for(let h=0;h<k;h++){b[h]-=eta*dz[h];for(let j=0;j<4;j++)W[h][j]-=eta*dz[h]*x[j];}
    }
  }
  return x=>forward(x)[1];
}
const models=new Map();
function cell(row,tag,v){const c=document.createElement(tag);if(tag==="th")c.scope="row";c.textContent=v;row.append(c);}
function rows(id,values) {
  const body=document.getElementById(id);body.replaceChildren();
  values.forEach((v,i)=>{const row=document.createElement("tr");cell(row,"th",series[i]);v.forEach(n=>cell(row,"td",n.toFixed(2)));body.append(row);});
}
const byId=id=>document.getElementById(id);
test.forEach((_,i)=>byId("example").add(new Option(String(i+1),String(i))));
function update(){
  const k=Number(byId("width").value);
  if(!models.has(k))models.set(k,[pca(k),autoencoder(k)]);
  const x=test.map(v=>scale(v.map((n,i)=>i===3&&byId("batch").value==="shift"?n/10:n)));
  const z=models.get(k).map(m=>x.map(m)), selected=Number(byId("example").value);
  rows("errors",vector(4,j=>z.map(pred=>Math.sqrt(pred.reduce((s,p,i)=>s+(p[j]-x[i][j])**2,0)/x.length))));
  rows("values",vector(4,j=>[x,...z].map(a=>raw(a[selected])[j])));
}
["width","batch","example"].forEach(id=>byId(id).addEventListener("change",update));
update();
