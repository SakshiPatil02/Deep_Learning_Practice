import numpy as np

def convolutional_layer(image,kernal):

    row,col=image.shape
    krow,kcol=kernal.shape
    rfmap=row-krow+1
    cfmap=col-kcol+1
    feature_map=np.zeros((rfmap,cfmap))

    for i in range(0,rfmap):
        for j in range(0,cfmap):
            region=image[i:krow+i,j:kcol+j]
            multiplication=region*kernal
            sum=np.sum(multiplication)
            feature_map[i][j]=sum
            
    print("Output post convolutional layer : ")
    print(feature_map)        
    return feature_map    

def relu_layer(image):
    output=np.maximum(0,image)
    print("Output post applying ReLU : ")
    print(output)
    return output
    
def pooling_layer(image):
    row,col=image.shape
    orow=row//2
    ocol=col//2
    pool=np.zeros((orow,ocol))
    for i in range(0,row,2):
        for j in range(0,col,2):
            
            block=image[i:i+2,j:j+2]
            if block.shape != (2,2):
                continue

            max=np.max(block)
            pool[i][j]=max
    print("Post pooling ")
    print(pool)
    return pool
    
def flattened_layer(image):
    fco=image.flatten()
    print("Output of flattened : ")
    print(fco)
    return fco

def fully_connected_layer(image):
    weight=np.array([1,1,1,1])
    bias=0
    multiplication=weight*image
    summation=np.sum(multiplication)+bias

    return summation

def main():

    image=np.array([[0,0,0,0,0],
                    [0,0,0,0,0],
                    [1,1,1,1,1],
                    [0,0,0,0,0],
                    [0,0,0,0,0]])
    
    kernal=np.array([[-1,1,-1],
                     [-1,1,-1],
                     [-1,1,-1]])    
    
    print("Input 5*5 Grayscale matrix")
    print(image)

    print("Kernal 3*3 matrix")
    print(kernal)

    print("***Convolutional Layer***")
    con=convolutional_layer(image,kernal)

    print("***Relu Layer***")
    relu=relu_layer(con)

    print("***Max Pooling Layer***")
    pool=pooling_layer(relu)

    print("***Flattened Layer****")
    fl=flattened_layer(pool)

    print("***Fully Connected Layer***")
    result=fully_connected_layer(fl)

    if(result>0):
        print("Vertical Edge")
    else:
        print("Horizontal Edge")
    
if __name__=="__main__":
    main()