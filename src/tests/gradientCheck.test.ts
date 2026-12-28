import {describe,it,expect} from 'vitest'
import {NeuralNetwork} from '../engine/mlp/NeuralNetwork'
import type {Activation,Loss} from '../engine/types'
import {dataset} from '../datasets/logicGates'
import {Matrix} from '../engine/core/matrix'
import {activate,derivative} from '../engine/core/activations'
import {lossValue} from '../engine/core/losses'
describe('Numerical gradient checking',()=>{
 for(const activation of ['sigmoid','tanh','relu','leaky_relu'] as Activation[])for(const loss of ['mse','bce'] as Loss[])it(activation+' '+loss+' all parameters, two hidden layers',()=>{const n=new NeuralNetwork([{size:3,activation},{size:2,activation}],13);n.layers.forEach(l=>l.biases.fill(.23));const s={inputs:[.37,-.80],target:1 as const},analytic=n.gradients(s,loss).grads;const value=()=>lossValue(n.forward(s.inputs).at(-1)!.z[0],s.target,loss);for(let li=0;li<n.layers.length;li++){const l=n.layers[li];for(const [params,expected] of [[l.weights.data,analytic[li].weights.flat()],[l.biases,analytic[li].biases]] as const){for(let i=0;i<params.length;i++){const old=params[i];params[i]=old+.001;const plus=params[i],a=value();params[i]=old-.001;const minus=params[i],b=value();params[i]=old;const numerical=(a-b)/(plus-minus);expect(Math.abs(numerical-expected[i])).toBeLessThan(0.0003+Math.abs(numerical)*.003)}}}})
 it('batch gradients are the arithmetic mean',()=>{const n=new NeuralNetwork();const data=dataset('XOR');const a=n.planBatch(data,'bce',.5,1,0);const singles=data.map(s=>n.gradients(s,'bce').grads);a.gradients.forEach((g,i)=>g.weights.forEach((row,j)=>row.forEach((v,k)=>expect(v).toBeCloseTo(singles.reduce((sum,s)=>sum+s[i].weights[j][k],0)/4,10))))})
 it('XOR converges, seed 42, tanh 2-4-1, BCE, full batch, eta 0.8',()=>{const n=new NeuralNetwork(),data=dataset('XOR'),initial=n.evaluate(data,'bce').averageLoss;for(let e=1;e<=2000;e++)n.trainEpoch(data,4,'bce',.8,e);expect(n.evaluate(data,'bce').accuracy).toBe(1);expect(n.evaluate(data,'bce').averageLoss).toBeLessThan(initial*.2)})
 it('stable extreme logits',()=>{expect(lossValue(1000,0,'bce')).toBeCloseTo(1000);expect(lossValue(-1000,1,'bce')).toBeCloseTo(1000)})
 it('matrix and derivative operations',()=>{const m=new Matrix(2,2,[1,2,3,4]);expect(m.multiply([2,3])).toEqual([8,18]);expect(m.transposeMultiply([1,2])).toEqual([7,10]);expect(activate(0,'sigmoid')).toBe(.5);expect(derivative(0,'sigmoid')).toBe(.25)})
 it('seed and trace independence; update once',()=>{const a=new NeuralNetwork(),b=new NeuralNetwork();expect(a.layers[0].weights.data).toEqual(b.layers[0].weights.data);const plan=a.planBatch(dataset('XOR'),'bce',.5,1,0),before=plan.traces[0].weights[0][0];a.apply(plan);expect(plan.traces[0].weights[0][0]).toBe(before);expect(a.layers[0].weights.data).not.toEqual(b.layers[0].weights.data)})
 it('rejects invalid inputs',()=>{const n=new NeuralNetwork();expect(()=>n.forward([NaN,0])).toThrow();expect(()=>n.planBatch([],'bce',.1,1,0)).toThrow();expect(()=>new NeuralNetwork([])).toThrow()})
})
