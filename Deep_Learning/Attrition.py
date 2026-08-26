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
    new_input=[[46,1450,5,6,9]]
    inp=scaler.fit_transform(new_input)
    result=model.predict(inp)

def main():

    X=[[25,500,12,1,2],
       [30,700,24,0,1],
       [45,1200,6,5,8],
       [50,1500,5,6,10],
       [28,600,18,1,1],
       [35,800,30,0,0],
       [48,1400,4,7,9],
       [52,1600,3,8,12],
       [27,550,20,0,1],
       [42,1300,8,4,7]]
    
    Y=[0,0,1,1,0,0,1,1,0,1]

    print("Customer Attrition Case Study : ")

    result=myClassifier(X,Y)
    if result==0:
        print("Customer will stay")
    else:
        print("Customer will leave")   


if __name__=="__main__":
    main()