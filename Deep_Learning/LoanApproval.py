import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
def myClassifier(x,y):
    
    scaler=StandardScaler()
    xnew=scaler.fit_transform(x)


    model=MLPClassifier((50,50),solver="adam",activation="relu",max_iter=1000)
    model.fit(xnew,y)
    evaluation=model.predict(xnew)
    acc=accuracy_score(evaluation,y)
    print("Accuracy score is : ",acc*100)
    new_input=[[55000,70,400000,10000,1]]
    inp=scaler.fit_transform(new_input)
    result=model.predict(inp)    

def main():

    X=[[25000,600,200000,10000,0],
       [40000,700,300000,8000,1],
       [60000,750,500000,12000,1],
       [20000,550,150000,15000,0],
       [80000,800,700000,10000,1],
       [35000,650,250000,9000,1],
       [18000,500,100000,12000,0],
       [90000,850,800000,15000,1],
       [30000,580,200000,14000,0],
       [70000,780,600000,10000,1]]
    
    Y=[0,1,1,0,1,1,0,1,0,1]

    print("Loan approval case study")

    result=myClassifier(X,Y)
    if result==0:
        print("Loan Rejected")
    else:
        print("Loan Approved")  

if __name__=="__main__":
    main()