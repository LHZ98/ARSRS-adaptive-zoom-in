import re
import numpy as np

def isplit_by_n(ls, n):
    for i in range(0, len(ls), n):
        yield np.mean(np.array(ls[i:i+n]))

def split_by_n(ls, n):
    return list(isplit_by_n(ls, n))

scoresPI = []
with open("scoreSingle21_12.txt", "r") as f:
    for line in f.readlines():
        #line = line.split(':')
        line = line.split('\n')
        #print(line[1])
        if line[0] != '\n':
            #print(line[1])
            #scoresPI.append(float(line[1]))
            scoresPI.append(float(line[0]))

scoresL1 = []
scoresGAN = []
for i in range(len(scoresPI)):
    if i % 2 == 0:
        scoresL1.append(scoresPI[i])
    else:
        scoresGAN.append(scoresPI[i])
#print(len(scoresL1))
#print(scoresL1)
#print(scoresGAN)
averagePIL1 = split_by_n(scoresL1,5)
averagePIGAN = split_by_n(scoresGAN,5)
#offset = np.array(averagePIL1) - np.array(averagePIGAN)
#print(offset)
print(averagePIL1)
print(averagePIGAN)
