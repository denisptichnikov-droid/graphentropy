"""Inspect a fresh local text. No request or prompt is sent to any service."""
import argparse
from large import Story,Large,jac,spectral,np
def inspect(model,text):
    ids=np.array(model.encode(text))
    if len(ids)<4 or len(ids)>128:
        raise ValueError(f'Provide a text of 4 to 128 tokens including BOS. Got {len(ids)}.')
    print('Local model parameters',model.n_parameters,'tokens',len(ids))
    print('Prediction, greedy decoding:',model.greedy(text,steps=12))
    print('Layer   response_F    maximum_sv    entropy    effective_rank    first_mode_share')
    for layer,J in enumerate(jac(model,ids),1):
        a,b,h,r=spectral(J)
        print(f'{layer:5d}   {a:10.4f}    {b:10.4f}    {h:7.3f}    {r:14.3f}    {(b/a)**2:16.2%}')
    print('Source is token T-3. Output is the last token at the indicated block. A single context cannot define a neighborhood curvature.')
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('text',nargs='?',default='Once upon a time, there was a little girl.')
    args.add_argument('--model',choices=['260k','15m'],default='260k')
    a=args.parse_args()
    inspect(Large() if a.model=='15m' else Story(),a.text)
