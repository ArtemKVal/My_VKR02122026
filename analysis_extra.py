from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from schema import FEATURES,MODULUS,STRENGTH,RATIO,MODEL_FILES
from study import iqr_mask,load_data,split_data,NN_NAME
from network import predict_ratio,MatrixFillerRecommenderNN
import joblib, torch
out=Path('results')
def distributions(train):
    # Короткие подписи идут в порядке столбцов исходной таблицы.
    names=['Соотношение','Плотность','Модуль компонента','Отвердитель','Эпоксидные группы','Температура вспышки','Поверхн. плотность','Модуль при растяжении','Прочность','Расход смолы','Угол','Шаг','Плотность нашивки']
    x=train.loc[iqr_mask(train[FEATURES[MODULUS]])]
    # Здесь привожу данные к шкале 0–1 только для рисунка. Модели обучают свои преобразования внутри CV.
    norm=(x-x.min())/(x.max()-x.min())
    stats=train.describe().T
    stats['min_fit']=x.min()
    stats['max_fit']=x.max()
    stats['min_norm']=norm.min()
    stats['max_norm']=norm.max()
    stats.to_csv(out/'statistics.csv')
    # Делю 13 переменных на два рисунка, чтобы можно было прочесть подписи.
    for k,ids in enumerate([range(7),range(7,13)]):
        f,ax=plt.subplots(len(ids),3,figsize=(10,10))
        for j,i in enumerate(ids):
            a,b,c=ax[j]
            a.hist(train.iloc[:,i],bins=22,color='#245579')
            a.set_title(names[i],fontsize=10)
            b.boxplot(train.iloc[:,i],orientation='horizontal')
            b.set_yticks([])
            c.hist(norm.iloc[:,i],bins=22,color='#008779')
            for q in (a,b,c):q.tick_params(labelsize=8)
        f.tight_layout()
        f.savefig(out/f'dist{k}.png',dpi=150)
        plt.close(f)
    return stats
def diagnostics(test,predictions,selected):
    rows=[]
    for target,name in selected.items():
        p=predictions['Test',target,name]
        y=test[target].to_numpy()
        rows.append(pd.DataFrame(dict(target=target,index=test.index,actual=y,prediction=p,error=y-p,absolute=np.abs(y-p))))
    # Сохраняю ошибки построчно. По графику проверяю, меняется ли разброс при росте прогноза.
    errors=pd.concat(rows)
    errors.to_csv(out/'residuals.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,(_,g),label in zip(axes,errors.groupby('target',sort=False),['Модуль, ГПа','Прочность, МПа','Соотношение']):
        ax.scatter(g.prediction,g.error,s=12,alpha=.5)
        ax.axhline(0,color='black',lw=1)
        ax.set(title=label,xlabel='Прогноз',ylabel='Факт минус прогноз')
    fig.savefig(out/'residuals.png',dpi=160)
    plt.close(fig)
    return errors
# Повторяю расчёт с диска в отдельном процессе. Так обнаружу расхождение между ноутбуком и приложением.
def verify():
    train,test=split_data(load_data()[2])
    distributions(train)
    selected=pd.read_csv(out/'selected.csv').set_index('Цель')['Модель'].to_dict()
    preds={}
    for target,fn in MODEL_FILES.items():
        obj=joblib.load(Path('models')/fn)
        assert obj['features']==FEATURES[target]
        preds['Test',target,selected[target]]=obj['pipeline'].predict(test[FEATURES[target]])
    art=joblib.load('models/nn_artifacts.joblib')
    assert art['features']==FEATURES[RATIO]
    nets=[]
    for state in torch.load('models/matrix_filler_nn.pt',map_location='cpu',weights_only=True):
        m=MatrixFillerRecommenderNN(10)
        m.load_state_dict(state)
        nets.append(m.eval())
    preds['Test',RATIO,NN_NAME]=predict_ratio(nets,art,test[FEATURES[RATIO]])
    # Сверяю RMSE загруженных моделей с итоговой таблицей, без нового обучения.
    df=pd.read_csv(out/'comparison.csv')
    for (_,t,n),p in preds.items():
        rmse=np.mean((test[t].values-p)**2)**.5
        print(t,rmse)
        assert abs(rmse-df.loc[(df['Цель']==t)&(df['Модель']==n),'RMSE'].iloc[0])<1e-5
    diagnostics(test,preds,selected)
if __name__=='__main__':verify()
