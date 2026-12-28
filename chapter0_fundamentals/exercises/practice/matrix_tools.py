def shape(m):
    return (len(m), len(m[0]))

def transpose(m):
    transposed_full = []
    for i in range(shape(m)[1]):
        transposed_row = []
        for row in m:
            transposed_row.append(row[i])
        transposed_full.append(transposed_row)
    return transposed_full

def transpose_new(m):
    return [[row[i] for row in m] for i in range(shape(m)[1])]

def matmul(a, b):
    if shape(a)[1] != shape(b)[0]:
        raise ValueError("The shapes of the matrices doesn't fit")
    else:
        b = transpose(b)
        answer = []
        for i in range(shape(a)[0]):
            answer_row = []
            for j in range(shape(b)[0]):
                answer_row.append(sum([x * y for (x, y) in zip(a[i], b[j])]))
            answer.append(answer_row)
        return answer

def reshape(flat, rows, cols):
    if len(flat) != rows * cols:
        raise ValueError("Invalid inputs; empty cells possible")
    else:
        answer = []
        for i in range(rows):
            answer.append(flat[(i * cols):((i + 1) * cols)])
        return answer

if __name__ == "__main__":
    print(shape([[1, 2, 3], [4, 5, 6]]))
    print(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]))