import {beforeEach,describe,it,expect} from 'vitest'
import {useSimulation} from '../store/simulationStore'
import {NeuralNetwork} from '../engine/mlp/NeuralNetwork'
import {dataset} from '../datasets/logicGates'
import {lossValue} from '../engine/core/losses'
const s=()=>useSimulation.getState()
beforeEach(()=>s().configure({datasetName:'XOR',specs:[{size:4,activation:'tanh'}],seed:42,eta:.8,loss:'bce',batchSize:4,maxEpochs:10}))
describe('Simulation state',()=>{
 it('forward and backward do not mutate weights; complete update commits once',()=>{const before=Array.from(s().model.layers[0].weights.data);s().runPhase('forward');expect(s().history.at(-1)?.phase).toBe('loss');s().runPhase('backward');expect(s().history.at(-1)?.phase).toBe('backward');expect(Array.from(s().model.layers[0].weights.data)).toEqual(before);s().runPhase('update');expect(s().revision).toBe(1);expect(Array.from(s().model.layers[0].weights.data)).not.toEqual(before)})
 it('replay never applies parameters',()=>{s().batch();const before=Array.from(s().model.layers[0].weights.data),revision=s().revision;s().replay();for(let i=0;i<s().history.length-1;i++)s().step();expect(s().revision).toBe(revision);expect(Array.from(s().model.layers[0].weights.data)).toEqual(before)})
 it('reconfiguration invalidates partial traces',()=>{s().step();expect(s().plan).not.toBeNull();s().configure({specs:[{size:3,activation:'relu'},{size:2,activation:'sigmoid'}]});expect(s().model.layers.length).toBe(3);expect(s().history).toEqual([]);expect(s().plan).toBeNull();expect(s().revision).toBe(0)})
 it('updates follow descent and engine prohibits duplicate plan commits',()=>{const model=new NeuralNetwork(),plan=model.planBatch(dataset('XOR'),'mse',.3,1,0),t=plan.traces.find(t=>t.phase==='update')!;model.apply(plan);expect(model.layers[0].weights.get(0,0)).toBeCloseTo(t.weights[0][0]-.3*t.weightGradients![0][0],6);expect(()=>model.apply(plan)).toThrow()})
 it('epoch metrics are evaluated after updates',()=>{s().trainEpoch();expect(s().epochs[0].averageLoss).toBeCloseTo(s().model.evaluate(s().data,s().loss).averageLoss,10)})
 it('async generator cancels without mutation',async()=>{const n=new NeuralNetwork(),plan=n.planBatch(dataset('XOR'),'bce',.8,1,0),ac=new AbortController(),gen=n.traceSteps(plan,ac.signal);expect((await gen.next()).done).toBe(false);ac.abort();expect((await gen.next()).done).toBe(true)})
 it('output delta uses correct loss and gradients are finite',()=>{const n=new NeuralNetwork(),x=dataset('XOR')[0];for(const loss of ['bce','mse'] as const){const g=n.gradients(x,loss);expect(g.value).toBe(lossValue(g.f.at(-1)!.z[0],x.target,loss));expect(g.grads.flatMap(x=>x.weights.flat()).every(Number.isFinite)).toBe(true)}})
})
