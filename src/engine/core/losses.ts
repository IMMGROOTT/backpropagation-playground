import type {Loss} from '../types'
import {sigmoid} from './activations'
export function lossValue(z:number,y:number,loss:Loss){if(y!==0&&y!==1)throw Error('Binary label required');if(!Number.isFinite(z))throw Error('Non-finite logit');return loss==='bce'?Math.max(z,0)-z*y+Math.log1p(Math.exp(-Math.abs(z))):(sigmoid(z)-y)**2}
export function outputDelta(z:number,y:number,loss:Loss){const p=sigmoid(z);return loss==='bce'?p-y:2*(p-y)*p*(1-p)}
