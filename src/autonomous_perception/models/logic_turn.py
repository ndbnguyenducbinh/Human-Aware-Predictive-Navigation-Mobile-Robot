'''
input:
current_sign = [False, False, False, False, False]
# Thứ tự: [right, no_right, straight, left, no_left]
is_road_ahead = True if there is a road ahead, False if there is no road ahead


output:
turning_direction: 0 if the car is not turning, 1 if the car is turning right, -1 if the car is turning left

'''
import numpy as np

detect_sign = [False,False,False,False,True]
is_road_ahead = False #if there is a road ahead, False if there is no road ahead
def turning():
    #return 0 là thẳng, 1 là phải, -1 là trái
    detect_sign_array = np.array(detect_sign, dtype=int)#Chuyển thành ma trận
    A = np.array([[0, 1, 0],
                [1, 0, 1],
                [1, 0, 0],
                [0, 0, 1],
                [1, 1, 0]])
    C = np.dot(detect_sign_array, A)#Nhân 2 ma trận
    max_value = np.max(C) #Hệ số lớn nhất trong ma trận
    max_value_index = np.argmax(C) #Vị trí hệ số lớn nhất trong ma trận
    if (max_value!=0):
        if (C[0]==max_value and C[1]==max_value and C[2]!=max_value):#Vừa phải và thẳng
            if is_road_ahead:
                turing_output = 0
            else:
                turing_output = 1
        elif (C[0]==max_value and C[1]!=max_value and C[2]==max_value):#Vừa trái và thẳng
            if is_road_ahead:
                turing_output = 0
            else:
                turing_output = -1
        elif (C[0]!=max_value and C[1]==max_value and C[2]==max_value):#Vừa rẽ trái và rẽ phải (Chắc không có đâu nhỉ)
            pass
        elif (C[0]==max_value and C[1]==max_value and C[2]==max_value):#Vừa trái, phải và thẳng (Chắc không có đâu nhỉ)
            pass
        else:
            if (max_value_index==0):
                turing_output = 0
            elif (max_value_index==1):
                turing_output = 1
            elif (max_value_index==2):
                turing_output = -1
    else:
        turing_output = 0
    print(turing_output)
    return turing_output

turning()