import re
import numpy as np

def isplit_by_n(ls, n):
    for i in range(0, len(ls), n):
        yield np.mean(np.array(ls[i:i+n]))

def split_by_n(ls, n):
    return list(isplit_by_n(ls, n))

scoresPSNR = []
scoresSSIM = []
with open("scoreSingle14_41.txt", "r") as f:
    for line in f.readlines():
        line = re.split('[][,]', line)
        print(line)
        if line[0] != '\n' and line[0][0] != '#' and line[0][0] != ' ':
            scoresPSNR.append(float(line[1]))
            scoresSSIM.append(float(line[2]))

averagePSNR = split_by_n(scoresPSNR,5)
averageSSIM = split_by_n(scoresSSIM,5)
print(averagePSNR)
print(averageSSIM)