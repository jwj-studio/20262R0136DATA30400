"""Exp51 report: hits before and after attribute features."""
from fit51 import *
old=pd.read_csv(d/'category43/submission_48_exp43_mix.csv',dtype=str,keep_default_na=False)
new=pd.read_csv(w/'submission_51_attr_add.csv',dtype=str,keep_default_na=False)
assert new.shape==old.shape==(19858,11) and old.query_id.equals(new.query_id)
changed=(np.sort(new.values[:,1:],axis=1)!=np.sort(old.values[:,1:],axis=1)).any(1).sum()
X,c,rows=load('val');labels=c==g[va,None]
alt,prev=baseline('val')
s=prev+.2*np.load(w/'val_attr.npy')
def ranks(a):
 y=np.take_along_axis(labels,(-a).argsort(1,kind='stable'),1)
 return np.where(y.any(1),y.argmax(1)+1,141)
before,after=ranks(prev),ranks(s)
if not ((before<=10).sum()==1517 and (after<=10).sum()==1518): print('WARNING drift check report51:13: differs from the original run', flush=True)
delta=(after<=10).astype(int)-(before<=10)
pd.DataFrame(dict(val_row=rows,before=before,after=after,delta=delta)).to_csv(w/'ranks.csv',index=False)
print('changed',changed,'rank changes',list(zip(before[delta!=0].tolist(),after[delta!=0].tolist())))
lines=['# Exp51 세부 속성과 희귀 문구 비교','','## 결과와 선택','',f'기존 Exp48의 1,517건에서 1,518건으로 1건 늘었다. 새로 맞힌 3건과 놓친 2건의 양측 짝 이항검정 p값은 1.0이다. 검증 데이터를 반복 사용했고 가중치도 세 가지를 시험했다. 성능 개선을 확정할 근거는 부족하다. 기존 제출 후보를 유지하고 추가 비교용으로만 사용한다. 테스트 19,858건 중 상위 10개 상품 집합이 달라진 쿼리는 {changed:,}건이다. Kaggle에는 업로드하지 않았다.','',f'[Exp51 추가 후보]({(w/"submission_51_attr_add.csv").as_posix()}) · [기존 Exp48]({(d/"category43/submission_48_exp43_mix.csv").as_posix()})','',
'## 학습과 검증','','학습 18,000건 각각에 정답과 같은 세분류 등을 포함하는 오답 20개를 배치했다. 순서를 섞고 LightGBM LambdaRank로 378,000쌍에서 정답을 높은 순위에 놓는 점수를 학습했다. 검증 2,000건에 대해 Exp48과 동일한 140개 후보를 사용했다. 정답 상품은 학습과 검증에서 겹치지 않는다. 외부 데이터와 생성형 모델을 사용하지 않았다.','',
'속성 점수는 단위 환산, 수치의 3% 허용 오차, 모델명, 색상, 재질, 크기, 모양, 기능, 제목 우선 비교와 리뷰 간 반복을 반영한다. 부정 또는 비교를 나타내는 단어가 근처에 있으면 해당 속성을 별도로 센다. 문장 의미를 완전히 해석하는 방식은 아니므로 오탐이 가능하다. 실제 정답 후보의 30.64%에서도 하나 이상의 충돌이 감지되어 후보 제외에는 사용하지 않았다. 문구 점수는 한 단어와 연속 두 단어의 상품 빈도, 제목 일치, 리뷰 간 반복을 사용한다. 정답 상품 라벨로 학습했으며 개별 속성별 정답 라벨은 없다.','',
'## 비교 결과','','동일 세분류의 학습 상품과 검증 정답을 비교한 59,373쌍에서 동점은 절반으로 계산했다. 전체 후보 열은 정답이 후보에 있는 1,896건의 정답 대 오답 쌍별 정확도다. 두 열은 최종 Recall@10과 별개다.','',
'| 추가 모델 | 전체 후보 | 같은 세분류 |','|---|---:|---:|']
for a in pd.read_csv(w/'direct.csv').merge(pd.read_csv(w/'same.csv'),on='method').itertuples():
 lines.append(f'| {a.method} | {a.pair_x:.2%} | {a.pair_y:.2%} |')
for name,title in [('add','기존 Exp48 점수에 가중 합산'),('rank','기존 순위 모델에 특징을 추가하고 재학습')]:
 lines+=['',f'### {title}','','| 방식 | Recall@10 | 추가 성공 | 새 실패 | 순증 |','|---|---:|---:|---:|---:|']
 for a in pd.read_csv(w/(name+'.csv')).itertuples():
  lines.append(f'| {a.method} | {a.R10:.2%} | {a.gain} | {a.loss} | {a.net} |')
lines+=['','attr은 속성, lex는 희귀 문구, joint는 두 특징을 함께 학습한 점수다. all은 세 점수를 모두 추가한다. mix는 재학습한 점수와 Exp40 alt를 같은 비율로 합친다. control_mix로 Exp48을 재현했다.','',
'## 안정성 및 재현','','Exp48에 속성 점수를 0.2배 더한 방식의 시드 42, 7, 123별 순증은 각각 −1건, −3건, +1건이다. 세 시드의 점수를 평균하고 순위를 매기면 +1건이다. 같은 검증셋을 사용하므로 독립적인 반복 검증은 아니다.','',
'기존 프로젝트의 outputs/39_joint_aspect 폴더에 있는 rank40.py와 Exp36·40·43의 캐시가 필요하다. 실행 순서는 attr51.py val fit test, fit51.py val, rank51.py val, check51.py, fit51.py test, rank51.py test, report51.py다.']
(w/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
