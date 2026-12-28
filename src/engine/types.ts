export type Activation='sigmoid'|'tanh'|'relu'|'leaky_relu'
export type Loss='bce'|'mse'
export type Initialization='auto'|'xavier'|'he'
export type Sample={inputs:number[];target:0|1}
export type LayerSpec={size:number;activation:Activation}
export interface StepTrace {
 epoch:number;sampleIndex:number;layerId:string;layer:number;phase:'forward'|'activation'|'loss'|'backward'|'update';
 isOutput:boolean;activationFunction:Activation;inputs:number[];weights:number[][];biases:number[];
 weightedProducts:number[][];preActivations:number[];activations:number[];activationDerivatives:number[];
 target:number[];prediction:number[];loss:number;
 errorSignals?:number[];weightGradients?:number[][];biasGradients?:number[];inputGradients?:number[];
 updatedWeights?:number[][];updatedBiases?:number[];batchSize?:number;learningRate:number;lossFunction:Loss
}
export interface EpochSummary {epoch:number;averageLoss:number;accuracy:number;gradientNorm:number;sampleTrace:StepTrace[]}
