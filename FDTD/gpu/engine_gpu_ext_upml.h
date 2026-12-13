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

#ifndef ENGINE_GPU_EXT_UPML_H
#define ENGINE_GPU_EXT_UPML_H

#include "engine_gpu.h"

#include <vector>

class Operator_Ext_UPML;

//! One UPML slab on the device: Engine_Ext_UPML for Engine_GPU.
/*!
	The UPML hooks run inside the core kernels (gpu_backend.h, "UPML, fused
	into the core update"), so this extension's own hooks do nothing. It
	keeps the CPU priority and describes its slab; Engine_GPU uploads all
	slabs together (Upload) and passes them to the core kernels.

	Fusing pre, core and post is exact only while nothing runs between the
	UPML pre and post hooks, i.e. while the UPML extensions come first in
	the sorted extension list (CheckOrder).
*/
class Engine_GPU_Ext_UPML : public Engine_GPU_Extension
{
public:
	Engine_GPU_Ext_UPML(Operator_Ext_UPML* op_ext);
	virtual ~Engine_GPU_Ext_UPML();

	//! Nothing to upload per slab: see Upload(exts, ...).
	virtual bool Upload(std::string& err);
	virtual void FreeDevice() {}
	virtual size_t GetDeviceBytes() const {return 0;}
	virtual bool CollectVoltEdges(std::vector<VoltEdge>& out) const {(void)out; return true;}

	//! The slab's box and host coefficient arrays; false for a slab with no
	//! lines (Create_UPML makes one when a box is exactly two lines wider
	//! than the PMLs on either side of it), which does nothing on the CPU.
	bool GetSlab(gpu_upml_slab& slab) const;

	//! The non-empty slabs of all UPML extensions in exts, in list order.
	//! When x1 > 0, clips slab x-extents to [x0, x1) and shifts by x_offset
	//! (returning only the geometry; coeff pointers remain pointing to the full
	//! slab unless Upload is called).
	static std::vector<gpu_upml_slab> Slabs(const std::vector<Engine_Extension*>& exts,
											unsigned int x0 = 0, unsigned int x1 = 0, unsigned int x_offset = 0);
	//! Upload the slabs of all UPML extensions in exts; NULL (and *err) on
	//! failure, also NULL without error if there is none.
	static gpu_upml* Upload(const std::vector<Engine_Extension*>& exts, const gpu_core_grid& grid,
							gpu_stream_t stream, std::string& err,
							bool double_buffer_volt = false, bool double_buffer_curr = false,
							unsigned int x0 = 0, unsigned int x1 = 0, unsigned int x_offset = 0);
	//! false (with the reason) unless every UPML extension in the sorted list
	//! comes before every other extension.
	static bool CheckOrder(const std::vector<Engine_Extension*>& sorted, std::string& err);

protected:
	Operator_Ext_UPML* m_Op_UPML;
};

#endif // ENGINE_GPU_EXT_UPML_H
