export class Matrix{
 readonly data:Float32Array
 constructor(public rows:number,public cols:number,values?:ArrayLike<number>){if(rows<1||cols<1||!Number.isInteger(rows)||!Number.isInteger(cols))throw Error('Invalid shape');if(values&&values.length!==rows*cols)throw Error('Shape mismatch');this.data=values?new Float32Array(values):new Float32Array(rows*cols);if(!this.data.every(Number.isFinite))throw Error('Invalid parameters')}
 get(r:number,c:number){return this.data[r*this.cols+c]}
 row(r:number){return Array.from(this.data.slice(r*this.cols,(r+1)*this.cols))}
 toArray(){return Array.from({length:this.rows},(_,r)=>this.row(r))}
 multiply(v:ArrayLike<number>){if(v.length!==this.cols)throw Error('Shape mismatch');return Array.from({length:this.rows},(_,r)=>this.row(r).reduce((s,w,i)=>s+w*v[i],0))}
 transposeMultiply(v:ArrayLike<number>){if(v.length!==this.rows)throw Error('Shape mismatch');return Array.from({length:this.cols},(_,c)=>Array.from({length:this.rows},(_,r)=>this.get(r,c)*v[r]).reduce((a,b)=>a+b,0))}
}
