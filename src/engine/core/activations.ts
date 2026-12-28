import type {Activation} from '../types'
export const sigmoid=(z:number)=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z))
export function activate(z:number,kind:Activation,alpha=.01){switch(kind){case 'sigmoid':return sigmoid(z);case 'tanh':return Math.tanh(z);case 'relu':return Math.max(0,z);case 'leaky_relu':return z>0?z:alpha*z}}
export function derivative(z:number,kind:Activation,alpha=.01){switch(kind){case 'sigmoid':{const a=sigmoid(z);return a*(1-a)}case 'tanh':return 1-Math.tanh(z)**2;case 'relu':return z>0?1:0;case 'leaky_relu':return z>0?1:alpha}}
