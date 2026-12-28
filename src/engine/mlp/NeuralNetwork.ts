import {Matrix} from '../core/matrix'
import {activate,derivative} from '../core/activations'
import {lossValue,outputDelta} from '../core/losses'
import {seededRandom} from '../core/random'
import type {Activation,Loss,Initialization,Sample,LayerSpec,StepTrace,EpochSummary} from '../types'
export interface Layer{weights:Matrix;biases:Float32Array;activation:Activation}
export interface Gradient{weights:number[][];biases:number[]}
export type Forward={inputs:number[];products:number[][];z:number[];a:number[];derivatives:number[]}
export type BatchPlan={traces:StepTrace[];gradients:Gradient[];norm:number;layerNorms:number[]}
export class NeuralNetwork{
 readonly layers:Layer[]
 private applied=new WeakSet<BatchPlan>()
 constructor(public specs:LayerSpec[]=[{size:4,activation:'tanh'}],public seed=42,public initialization:Initialization='auto',public alpha=.01){
 if(specs.length<1||specs.length>4||specs.some(s=>!Number.isInteger(s.size)||s.size<1||s.size>16)||!Number.isFinite(alpha)||alpha<=0||alpha>=1)throw Error('Invalid architecture')
 const r=seededRandom(seed);let inputs=2
 this.layers=[...specs,{size:1,activation:'sigmoid' as Activation}].map(s=>{const he=initialization==='he'||(initialization==='auto'&&['relu','leaky_relu'].includes(s.activation)),limit=Math.sqrt(he?6/inputs:6/(inputs+s.size));const w=new Matrix(s.size,inputs,Array.from({length:s.size*inputs},()=> (r()*2-1)*limit));inputs=s.size;return{weights:w,biases:new Float32Array(s.size),activation:s.activation}})
 }
 get parameterCount(){return this.layers.reduce((n,l)=>n+l.weights.data.length+l.biases.length,0)}
 forward(input:number[]):Forward[]{if(input.length!==2||!input.every(Number.isFinite))throw Error('Expected two finite inputs');let a=[...input];return this.layers.map(l=>{const inputs=a;const products=l.weights.toArray().map(row=>row.map((w,j)=>w*inputs[j]));const z=products.map((row,i)=>row.reduce((s,v)=>s+v,l.biases[i]));if(!z.every(Number.isFinite))throw Error('Non-finite forward computation');a=z.map(v=>activate(v,l.activation,this.alpha));return{inputs,products,z,a,derivatives:z.map(v=>derivative(v,l.activation,this.alpha))}})}
 predict(input:number[]){let a=input;for(const l of this.layers){const z=l.weights.multiply(a);a=z.map((v,i)=>activate(v+l.biases[i],l.activation,this.alpha))}return a[0]}
 gradients(sample:Sample,loss:Loss){if(sample.target!==0&&sample.target!==1)throw Error('Invalid label');const f=this.forward(sample.inputs),last=f.at(-1)!;const value=lossValue(last.z[0],sample.target,loss);const deltas:number[][]=[],inputGradients:number[][]=[],grads:Gradient[]=[];let delta=[outputDelta(last.z[0],sample.target,loss)];for(let i=this.layers.length-1;i>=0;i--){deltas[i]=delta;grads[i]={weights:delta.map(d=>f[i].inputs.map(x=>d*x)),biases:[...delta]};inputGradients[i]=this.layers[i].weights.transposeMultiply(delta);if(i>0)delta=inputGradients[i].map((d,j)=>d*f[i-1].derivatives[j])}return{f,grads,deltas,inputGradients,value,prediction:last.a[0]}}
 planBatch(batch:Sample[],loss:Loss,eta:number,epoch:number,sampleIndex:number):BatchPlan{
 if(!batch.length||!Number.isFinite(eta)||eta<=0)throw Error('Invalid batch or learning rate')
 const first=this.gradients(batch[0],loss),acc=first.grads.map(g=>({weights:g.weights.map(row=>[...row]),biases:[...g.biases]}));
 for(let n=1;n<batch.length;n++){const g=this.gradients(batch[n],loss).grads;g.forEach((l,i)=>{l.weights.forEach((row,j)=>row.forEach((v,k)=>acc[i].weights[j][k]+=v));l.biases.forEach((v,j)=>acc[i].biases[j]+=v)})}
 acc.forEach(l=>{l.weights=l.weights.map(row=>row.map(v=>v/batch.length));l.biases=l.biases.map(v=>v/batch.length)})
 const trace=(i:number,phase:StepTrace['phase']):StepTrace=>({epoch,sampleIndex,layerId:'L'+(i+1),layer:i,phase,isOutput:i===this.layers.length-1,activationFunction:this.layers[i].activation,inputs:[...first.f[i].inputs],weights:this.layers[i].weights.toArray(),biases:Array.from(this.layers[i].biases),weightedProducts:first.f[i].products.map(row=>[...row]),preActivations:[...first.f[i].z],activations:[...first.f[i].a],activationDerivatives:[...first.f[i].derivatives],target:[batch[0].target],prediction:[first.prediction],loss:first.value,learningRate:eta,lossFunction:loss})
 const traces:StepTrace[]=[];this.layers.forEach((_,i)=>traces.push(trace(i,'forward'),trace(i,'activation')));traces.push(trace(this.layers.length-1,'loss'))
 for(let i=this.layers.length-1;i>=0;i--){traces.push({...trace(i,'backward'),errorSignals:[...first.deltas[i]],weightGradients:first.grads[i].weights.map(row=>[...row]),biasGradients:[...first.grads[i].biases],inputGradients:[...first.inputGradients[i]]})}
 this.layers.forEach((l,i)=>{const g=acc[i];traces.push({...trace(i,'update'),batchSize:batch.length,weightGradients:g.weights.map(row=>[...row]),biasGradients:[...g.biases],updatedWeights:l.weights.toArray().map((row,j)=>row.map((w,k)=>Math.fround(w-eta*g.weights[j][k]))),updatedBiases:Array.from(l.biases,(b,j)=>Math.fround(b-eta*g.biases[j]))})})
 const layerNorms=acc.map(g=>Math.hypot(...g.weights.flat(),...g.biases));return{traces,gradients:acc,norm:Math.hypot(...layerNorms),layerNorms}
 }
 apply(plan:BatchPlan){if(this.applied.has(plan))throw Error('Batch already applied');const updates=plan.traces.filter(t=>t.phase==='update');if(updates.length!==this.layers.length||updates.some(t=>[...t.updatedWeights!.flat(),...t.updatedBiases!].some(v=>!Number.isFinite(v))))throw Error('Diverged: non-finite parameters');updates.forEach(t=>{this.layers[t.layer].weights.data.set(t.updatedWeights!.flat());this.layers[t.layer].biases.set(t.updatedBiases!)});this.applied.add(plan)}
 evaluate(data:Sample[],loss:Loss){if(!data.length)throw Error('Empty dataset');let total=0,correct=0,tp=0,tn=0,fp=0,fn=0;for(const s of data){if(s.target!==0&&s.target!==1)throw Error('Invalid label');const f=this.forward(s.inputs).at(-1)!;total+=lossValue(f.z[0],s.target,loss);const p=Number(f.a[0]>=.5);correct+=Number(p===s.target);if(p===1&&s.target===1)tp++;else if(p===0&&s.target===0)tn++;else if(p===1)fp++;else fn++}return{averageLoss:total/data.length,accuracy:correct/data.length,tp,tn,fp,fn,precision:tp+fp?tp/(tp+fp):null,recall:tp+fn?tp/(tp+fn):null,f1:2*tp+fp+fn?2*tp/(2*tp+fp+fn):null}}
 trainEpoch(data:Sample[],batchSize:number,loss:Loss,eta:number,epoch:number):EpochSummary{if(!data.length||!Number.isInteger(batchSize)||batchSize<1)throw Error('Invalid dataset or batch');let trace:StepTrace[]=[],norm=0,batches=0;for(let i=0;i<data.length;i+=batchSize){const plan=this.planBatch(data.slice(i,i+batchSize),loss,eta,epoch,i);this.apply(plan);trace=plan.traces;norm+=plan.norm;batches++}return{epoch,...this.evaluate(data,loss),gradientNorm:norm/batches,sampleTrace:trace}}
 async *traceSteps(plan:BatchPlan,signal?:AbortSignal){for(const step of plan.traces){if(signal?.aborted)return;yield structuredClone(step)}}
}
