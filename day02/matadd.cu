
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define ROW_SIZE 4
#define COL_SIZE 4
#define BLOCK_SIZE 2

__global__ void matAdd(float* matA, float* matB, float* matC, int numElements) {
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int idx = row * COL_SIZE + col;
	if (idx < numElements) {
		matC[idx] = matA[idx] + matB[idx];
	}
}

int main(void) {
	float* hMatA;
	float* hMatB;
	float* hMatC;

	float* dMatA;
	float* dMatB;
	float* dMatC;

	int exitCode = EXIT_SUCCESS;
	cudaError_t res = cudaSuccess;

	dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
	dim3 gridDim((COL_SIZE + blockDim.x - 1) / blockDim.x, (ROW_SIZE + blockDim.y - 1) / blockDim.y);

	float epsilon = 1e-5;

	hMatA = (float*)malloc(ROW_SIZE * COL_SIZE * sizeof(float));
	if (hMatA == NULL) {
		fprintf(stderr, "failed to allocate memory to host matrix A");
		exitCode = EXIT_FAILURE;
		goto exit;
	}

	hMatB = (float*)malloc(ROW_SIZE * COL_SIZE * sizeof(float));
	if (hMatB == NULL) {
		fprintf(stderr, "failed to allocate memory to host matrix B");
		exitCode = EXIT_FAILURE;
		goto freeHA;
	}

	hMatC = (float*)malloc(ROW_SIZE * COL_SIZE * sizeof(float));
	if (hMatC == NULL) {
		fprintf(stderr, "failed to allocate memory to host matrix C");
		exitCode = EXIT_FAILURE;
		goto freeHB;
	}

	for (int i = 0; i < ROW_SIZE; ++i) {
		for (int j = 0; j < COL_SIZE; ++j) {
			hMatA[i * COL_SIZE + j] = 1.0f;
			hMatB[i * COL_SIZE + j] = 2.0f;
		}
	}

	res = cudaMalloc((void**)&dMatA, ROW_SIZE * COL_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device matrix A");
		exitCode = EXIT_FAILURE;
		goto freeHC;
	}

	res = cudaMalloc((void**)&dMatB, ROW_SIZE * COL_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device matrix B");
		exitCode = EXIT_FAILURE;
		goto freeDA;
	}

	res = cudaMalloc((void**)&dMatC, ROW_SIZE * COL_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device matrix C");
		exitCode = EXIT_FAILURE;
		goto freeDB;
	}

	res = cudaMemcpy(dMatA, hMatA, ROW_SIZE * COL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy matrix A from host to device");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	res = cudaMemcpy(dMatB, hMatB, ROW_SIZE * COL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy matrix B from host to device");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	// call kernel
	matAdd << <gridDim, blockDim >> > (dMatA, dMatB, dMatC, ROW_SIZE * COL_SIZE);
	res = cudaGetLastError();
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to call kernel function");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	res = cudaMemcpy(hMatC, dMatC, ROW_SIZE * COL_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy matrix C from host to device");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	for (int i = 0; i < ROW_SIZE; ++i) {
		for (int j = 0; j < COL_SIZE; ++j) {
			if (fabs(hMatC[i * COL_SIZE + j] - 3.0f) > epsilon) {
				fprintf(stderr, "failed to calculate matrix addition correctly");
				exitCode = EXIT_FAILURE;
				break;
			}	
		}
		if (exitCode == EXIT_FAILURE) {
			break;
		}
	}

	if (exitCode == EXIT_SUCCESS) {
		printf("calculate matrix addition correctly");
	}

freeDC:
	cudaFree(dMatC);	
freeDB:
	cudaFree(dMatB);
freeDA:
	cudaFree(dMatA);
freeHC:
	free(hMatC);
freeHB:
	free(hMatB);
freeHA:
	free(hMatA);
exit:
	return exitCode;
}
