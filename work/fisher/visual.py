from fisher import *
from summarize import f
def trim(rows,names):
    def val(v):
        try:return round(float(v),8)
        except:return v
    return [{k:val(z[k]) for k in names.split()} for z in rows]
def make():
    d={}
    d['train']=trim(load('curves.csv'),'step regime test test_kl or_mean fr_or Hmean scal_norm ric_grad entropy f_ent input_ric')
    d['depth']=trim(load('layers_summary.csv'),'model layer old_ent f_ent S_true S_lens ric_grad old_or fr_or entropy_p')
    d['geo']=trim(load('geo_pairs.csv'),'pair index_a index_b d_FR L_line L_opt H_bump')
    d['paths']=trim(load('geo_paths.csv'),'pair t H_arc H_line H_opt d_arc_opt d_arc_line')
    d['along']=trim(load('along.csv'),'pair fraction H ric_tangent scal_norm ric_grad')
    d['perf']=trim(f(load('forecast.csv'),regime='both'),'model target mae')
    d['trans']=trim([x for x in load('transf_ratios.csv') if x['numerator']=='average_F'],'panel condition amp denominator median_ratio lo95 hi95')
    html=(HERE/'template.html').read_text('utf8').replace('__DATA__',json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False))
    (HERE/'Fisher_Geometry.html').write_text(html,encoding='utf8')
if __name__=='__main__':make()
