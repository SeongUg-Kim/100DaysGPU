
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define ROW_SIZE 8
#define COL_SIZE 8
#define BLOCK_SIZE 4

__global__ void matVecMul(float* matA, float* vecB, float* matC) {
	int row = blockIdx.y * blockDim.y + threadIdx.y;
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	float cValue = 0.0f;
	if (row < ROW_SIZE && col < COL_SIZE) {
		for (int i = 0; i < COL_SIZE; ++i) {
			cValue += matA[row * COL_SIZE + col] * vecB[col];
		}
		matC[row * COL_SIZE + col] = cValue;
	}
}

int main(void) {
	float* hMatA;
	float* hVecB;
	float* hMatC;

	float* dMatA;
	float* dVecB;
	float* dMatC;

	dim3 dimBlock(BLOCK_SIZE, BLOCK_SIZE);
	dim3 dimGrid((COL_SIZE + dimBlock.x - 1) / dimBlock.x, (ROW_SIZE + dimBlock.y - 1) / dimBlock.y);

	int exitCode = EXIT_SUCCESS;
	cudaError_t cudaError = cudaSuccess;
	float epsilon = 1e-5;

	hMatA = (float*)malloc(ROW_SIZE * COL_SIZE * sizeof(float));
	if (hMatA == NULL) {
		fprintf(stderr, "failed to allocate memory to host matrix A");
		exitCode = EXIT_FAILURE;
		goto exit;
	}

	hVecB = (float*)malloc(COL_SIZE * sizeof(float));
	if (hVecB == NULL) {
		fprintf(stderr, "failed to allocate memory to host vector B");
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
			hMatA[i * COL_SIZE + j] = static_cast<float>(rand()) / RAND_MAX;
		}
	}

	for (int i = 0; i < COL_SIZE; ++i) {
		hVecB[i] = static_cast<float>(rand()) / RAND_MAX;
	}

	cudaError = cudaMalloc((void**)&dMatA, ROW_SIZE * COL_SIZE * sizeof(float));
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device matrix A");
		exitCode = EXIT_FAILURE;
		goto freeHC;
	}

	cudaError = cudaMalloc((void**)&dVecB, COL_SIZE * sizeof(float));
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device vector B");
		exitCode = EXIT_FAILURE;
		goto freeDA;
	}

	cudaError = cudaMalloc((void**)&dMatC, ROW_SIZE * COL_SIZE * sizeof(float));
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device matrix C");
		exitCode = EXIT_FAILURE;
		goto freeDB;
	}

	cudaError = cudaMemcpy(dMatA, hMatA, ROW_SIZE * COL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to copy memory from host matrix A to device matrix A");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	cudaError = cudaMemcpy(dVecB, hVecB, COL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to copy memory from host vector B to device vector B");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	matVecMul << <dimGrid, dimBlock >> > (dMatA, dVecB, dMatC);
	cudaError = cudaGetLastError();
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to run device kernel function");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}



freeDC:
	cudaError = cudaFree(dMatC);
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to deallocate device matrix C memory");
		exitCode = EXIT_FAILURE;
	}
freeDB:
	cudaError = cudaFree(dVecB);
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to deallocate device vector B memory");
		exitCode = EXIT_FAILURE;
	}
freeDA:
	cudaError = cudaFree(dMatA);
	if (cudaError != cudaSuccess) {
		fprintf(stderr, "failed to deallocate device matrix A memory");
		exitCode = EXIT_FAILURE;
	}
freeHC:
	free(hMatC);
freeHB:
	free(hVecB);
freeHA:
	free(hMatA);
exit:
	return exitCode;
}
