"use strict";
const series = ["Body mass index (kg/m²)", "Waist circumference (cm)", "Plasma triglycerides (mg/dL)", "Plasma high-density lipoprotein cholesterol (mg/dL)"];
const vector = (n, f) => Array.from({length:n}, (_,i)=>f(i));
const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
function random(seed) {
  return () => {seed=(Math.imul(1664525,seed)+1013904223)>>>0; return seed/4294967296;};
}
function samples(n,seed) {
  const r=random(seed), u=()=>2*r()-1;
  return vector(n,()=>{const a=u(), b=u();
    return [24+4*a+0.45*u(),83+8*a+2*b+u(),125+25*a+17*b+7*a*b+5*u(),52-5*a+6*b+1.8*u()];});
}
const train=samples(256,937);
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
  return {encode:x=>basis.map(q=>dot(q,x)),decode:z=>vector(4,j=>basis.reduce((s,q,h)=>s+z[h]*q[j],0))};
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
  return {encode:x=>forward(x)[0],decode:z=>V.map((v,j)=>dot(v,z)+c[j])};
}
function scenarioModel(model) {
  const z=X.map(model.encode), mean=vector(2,j=>z.reduce((s,v)=>s+v[j],0)/z.length);
  const sdZ=vector(2,j=>Math.sqrt(z.reduce((s,v)=>s+(v[j]-mean[j])**2,0)/z.length));
  const standard=v=>v.map((t,j)=>(t-mean[j])/sdZ[j]);
  const zz=z.map(standard), y=train.map(v=>v[0]-mu[0]);
  // Two-coordinate ridge normal equations, with unit penalty on both slopes.
  const [u,v]=[0,1].map(j=>zz.map(e=>e[j]));
  const a=dot(u,u)+1,b=dot(u,v),c=dot(v,v)+1,det=a*c-b*b;
  const w=[(c*dot(u,y)-b*dot(v,y))/det,(a*dot(v,y)-b*dot(u,y))/det];
  return (input,d)=>{
    const initial=model.encode(scale(input)), base=raw(model.decode(initial));
    const changed=initial.map((t,j)=>t+sdZ[j]*d*w[j]/dot(w,w));
    return [base,raw(model.decode(changed))];
  };
}
const models={pca:scenarioModel(pca(2)),ae:scenarioModel(autoencoder(2))};
const byId=id=>document.getElementById(id);
let index=0, input;
function update(){
  const shift=Number(byId("shift").value.replace("−","-"));
  const [base,scenario]=models[byId("model").value](input,shift);
  const diff=scenario.map((v,j)=>v-base[j]), signed=x=>(x>0?"+":"")+x.toFixed(2);
  byId("status").textContent="Synthetic profile "+index+" · Achieved BMI change: "+signed(diff[0])+" kg/m².";
  const body=byId("values");body.replaceChildren();
  series.forEach((label,j)=>{const tr=document.createElement("tr");
    [label,base[j].toFixed(2),scenario[j].toFixed(2),signed(diff[j])].forEach((s,i)=>{
      const cell=document.createElement(i===0?"th":"td");if(!i)cell.scope="row";cell.textContent=s;tr.append(cell);
    });body.append(tr);
  });
}
function generate(){index++;input=samples(1,crypto.getRandomValues(new Uint32Array(1))[0])[0];update();}
byId("generate").addEventListener("click",generate);
["model","shift"].forEach(id=>byId(id).addEventListener("change",update));
generate();
