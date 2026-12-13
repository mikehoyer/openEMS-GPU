/*
*	Copyright (C) 2026 openEMS-GPU contributors
*
*	This program is free software: you can redistribute it and/or modify
*	it under the terms of the GNU General Public License as published by
*	the Free Software Foundation, either version 3 of the License, or
*	(at your option) any later version.
*
*	This program is distributed in the hope that it will be useful,
*	but WITHOUT ANY WARRANTY; without even the implied warranty of
*	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*	GNU General Public License for more details.
*
*	You should have received a copy of the GNU General Public License
*	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef OPERATOR_GPU_H
#define OPERATOR_GPU_H

#include "FDTD/operator_multithread.h"

#include <vector>

//! Operator of the GPU engine (--engine=gpu).
/*!
	The setup is exactly the one of the default multithreaded CPU engine
	(threaded CalcECOperator, PEC, lumped elements, extensions, SSE
	compression), so both engines time-step the same coefficients. The only
	additions are the engine it creates and FlattenCoefficients, which writes
	the coefficients in the device layout of gpu_backend.h.
*/
class Operator_GPU : public Operator_Multithread
{
public:
	enum CoeffKind {COEFF_VV = 0, COEFF_VI = 1, COEFF_II = 2, COEFF_IV = 3};

	//! Create a new operator; numThreads is used for the setup (0: all cores)
	static Operator_GPU* New(unsigned int numThreads = 0);
	virtual ~Operator_GPU();

	//! Create the GPU engine. Returns NULL (with a message on stderr) if the
	//! model needs something the GPU engine does not support, or the device
	//! cannot be used; openEMS::SetupFDTD then fails with code 4.
	virtual Engine* CreateEngine();

	//! Write component n of a coefficient into dst, shaped [Nx][Ny][nzp] with
	//! z fastest (gpu_core_index without the component offset). The padding
	//! z = Nz..nzp-1 is written as 0. Bitwise equal to GetVV() etc.; uses up
	//! to numThreads threads (0: all cores).
	void FlattenCoefficients(unsigned int n, CoeffKind kind, float* dst, unsigned int nzp,
							 unsigned int numThreads = 0) const;

	//! The coefficients per cell, compressed for the device, per half step
	//! h (0: vv, vi; 1: ii, iv): rows[h] holds rows of 6 floats (vv[3],
	//! vi[3] or ii[3], iv[3]), one per bitwise distinct set in order of first
	//! use, and idx[h] one row index per cell, shaped [Nx][Ny][nzp] (padding:
	//! row 0). Built from the SSE compressed store, whose distinct 4-lane
	//! vectors bound the work. Returns false, with everything empty, if the
	//! store is not compressed or a half step has more than maxRows distinct
	//! sets; distinct[h] then holds how many were found before stopping.
	bool CompressCoefficients(std::vector<float> rows[2], std::vector<unsigned int> idx[2], unsigned int nzp,
							  size_t maxRows, size_t distinct[2]) const;

	//! The getter of a coefficient kind (for tests and checks).
	FDTD_FLOAT GetCoeff(CoeffKind kind, unsigned int n, unsigned int x, unsigned int y, unsigned int z) const;

	static const char* CoeffName(CoeffKind kind);

	//! Threads the setup used (after CalcECOperator), for host-side work.
	unsigned int GetNumThreads() const {return m_numThreads;}

	//! Static helpers working on any Operator_Multithread (Operator_GPU,
	//! Operator_Cylinder, Operator_CylinderMultiGrid). When xCount > 0, only
	//! the x-slab [xBegin, xBegin + xCount) is written (for multi-GPU ranks).
	static void FlattenOperatorCoefficients(const Operator_Multithread* op, unsigned int n, CoeffKind kind,
											float* dst, unsigned int nzp, unsigned int numThreads = 0,
											unsigned int xBegin = 0, unsigned int xCount = 0);
	static bool CompressOperatorCoefficients(const Operator_Multithread* op, std::vector<float> rows[2],
											 std::vector<unsigned int> idx[2], unsigned int nzp,
											 size_t maxRows, size_t distinct[2],
											 unsigned int xBegin = 0, unsigned int xCount = 0);
	static FDTD_FLOAT GetOperatorCoeff(const Operator_Multithread* op, CoeffKind kind, unsigned int n,
									   unsigned int x, unsigned int y, unsigned int z);
	static unsigned int GetOperatorNumThreads(const Operator_Multithread* op);

protected:
	Operator_GPU();

	static void FlattenOperatorLines(const Operator_Multithread* op, unsigned int n, CoeffKind kind, float* dst,
									 unsigned int nzp, unsigned int startX, unsigned int stopX, unsigned int xOrigin);
};

#endif // OPERATOR_GPU_H
