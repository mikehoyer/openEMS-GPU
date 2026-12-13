/*
*	Copyright (C) 2026 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include "operator_ext_debyematerial.h"
#include "engine_ext_debyematerial.h"
#include "operator_ext_cylinder.h"
#include "../operator_cylinder.h"

#include "tools/constants.h"
#include "CSPropDebyeMaterial.h"

#include <thread>
#include <vector>

using std::cerr;
using std::endl;

//! A Debye pole needs its relaxation time resolved by the timestep. The
//! trapezoidal update stays stable up to dT/tau of about 0.35, independent of
//! d_eps, so refuse a pole below three timesteps per relaxation time.
#define DEBYE_MIN_TAU_PER_DT 3.0

Operator_Ext_DebyeMaterial::Operator_Ext_DebyeMaterial(Operator* op) : Operator_Ext_Dispersive(op)
{
	m_PoleCount = 0;
	v_relax_ADE = NULL;
	v_drive_ADE = NULL;
	v_solve_ADE = NULL;
}

Operator_Ext_DebyeMaterial::Operator_Ext_DebyeMaterial(Operator* op, Operator_Ext_DebyeMaterial* op_ext) : Operator_Ext_Dispersive(op,op_ext)
{
	m_PoleCount = 0;
	v_relax_ADE = NULL;
	v_drive_ADE = NULL;
	v_solve_ADE = NULL;
}

void Operator_Ext_DebyeMaterial::DeleteArrays()
{
	for (int o=0; o<m_PoleCount; ++o)
	{
		if (v_relax_ADE!=NULL)
		{
			for (int n=0; n<3; ++n)
			{
				delete[] v_relax_ADE[o][n];
				delete[] v_drive_ADE[o][n];
			}
			delete[] v_relax_ADE[o];
			delete[] v_drive_ADE[o];
		}
	}
	delete[] v_relax_ADE;
	delete[] v_drive_ADE;
	v_relax_ADE = NULL;
	v_drive_ADE = NULL;

	if (v_solve_ADE!=NULL)
		for (int n=0; n<3; ++n)
			delete[] v_solve_ADE[n];
	delete[] v_solve_ADE;
	v_solve_ADE = NULL;
}

Operator_Ext_DebyeMaterial::~Operator_Ext_DebyeMaterial()
{
	DeleteArrays();
	m_PoleCount = 0;
}

Operator_Extension* Operator_Ext_DebyeMaterial::Clone(Operator* op)
{
	return new Operator_Ext_DebyeMaterial(op, this);
}

bool Operator_Ext_DebyeMaterial::BuildExtension()
{
	double dT = m_Op->GetTimestep();
	unsigned int pos[] = {0,0,0};
	double coord[3];
	unsigned int numLines[3] = {m_Op->GetNumberOfLines(0,true),m_Op->GetNumberOfLines(1,true),m_Op->GetNumberOfLines(2,true)};

	m_PoleCount = 0;
	std::vector<CSProperties*> props = m_Op->GetGeometryCSX()->GetPropertyByType(CSProperties::DEBYEMATERIAL);
	for (size_t n=0; n<props.size(); ++n)
	{
		CSPropDebyeMaterial* mat = dynamic_cast<CSPropDebyeMaterial*>(props.at(n));
		if (mat==NULL)
			return false; //sanity check, this should not happen
		if (mat->GetDispersionOrder()>m_PoleCount)
			m_PoleCount = mat->GetDispersionOrder();
	}
	if (m_PoleCount<1)
		return false; //no Debye material, drop this extension

	// collected in step: one entry per cell, m_PoleCount coefficient sets per direction
	std::vector<unsigned int> v_pos[3];
	std::vector<double> v_solve[3];
	std::vector<std::vector<double> > v_relax[3], v_drive[3];
	for (int n=0; n<3; ++n)
	{
		v_relax[n].resize(m_PoleCount);
		v_drive[n].resize(m_PoleCount);
	}

	// per cell scratch
	std::vector<std::vector<double> > relax(3), drive(3);
	for (int n=0; n<3; ++n)
	{
		relax[n].resize(m_PoleCount);
		drive[n].resize(m_PoleCount);
	}
	double S[3];

	bool warn_once = true;

	unsigned int nt = m_Op->GetSetupThreads();
	if (nt < 1) nt = 1;
	if (nt > numLines[0]) nt = numLines[0];

	struct DebyeThreadOut {
		std::vector<unsigned int> v_pos[3];
		std::vector<double> v_solve[3];
		std::vector<std::vector<double> > v_relax[3], v_drive[3];
		bool warned;
		std::string warn_name;
		double warn_tau;
		DebyeThreadOut() : warned(false), warn_tau(0.0) {}
	};
	std::vector<DebyeThreadOut> tOut(nt);
	for (unsigned int t = 0; t < nt; ++t)
	{
		for (int n = 0; n < 3; ++n)
		{
			tOut[t].v_relax[n].resize(m_PoleCount);
			tOut[t].v_drive[n].resize(m_PoleCount);
		}
	}

	auto scanRange = [&](unsigned int tid, unsigned int xLo, unsigned int xHi) {
		DebyeThreadOut& out = tOut[tid];
		unsigned int lpos[3];
		double lcoord[3];
		std::vector<std::vector<double> > lrelax(3), ldrive(3);
		for (int n = 0; n < 3; ++n)
		{
			lrelax[n].resize(m_PoleCount);
			ldrive[n].resize(m_PoleCount);
		}
		double lS[3];

		for (lpos[0] = xLo; lpos[0] < xHi; ++lpos[0])
		{
			for (lpos[1] = 0; lpos[1] < numLines[1]; ++lpos[1])
			{
				std::vector<CSPrimitives*> vPrims = m_Op->GetPrimitivesBoundBox(
					lpos[0], lpos[1], -1,
					(CSProperties::PropertyType)(CSProperties::MATERIAL | CSProperties::METAL)
				);
				bool hasDebye = false;
				for (size_t p = 0; p < vPrims.size(); ++p)
				{
					if (vPrims[p]->GetProperty() && vPrims[p]->GetProperty()->ToDebyeMaterial())
					{
						hasDebye = true;
						break;
					}
				}
				if (!hasDebye)
					continue;

				for (lpos[2] = 0; lpos[2] < numLines[2]; ++lpos[2])
				{
					bool b_pos_on = false;

					for (int n = 0; n < 3; ++n)
					{
						lS[n] = 0.0;
						for (int o = 0; o < m_PoleCount; ++o)
						{
							lrelax[n][o] = 0.0;
							ldrive[n][o] = 0.0;
						}

						if (m_Op->GetYeeCoords(n, lpos, lcoord, false) == false)
							continue;
						if (m_CC_R0_included && (n == 2) && (lpos[0] == 0))
							lcoord[1] = m_Op->GetDiscLine(1, 0);

						double vi;
						if (m_CC_R0_included && (n == 2) && (lpos[0] == 0))
							vi = m_Op_Cyl->m_Cyl_Ext->vi_R0[lpos[2]];
						else
							vi = m_Op->GetVI(n, lpos[0], lpos[1], lpos[2]);
						if (vi == 0)
							continue;

						CSProperties* prop = m_Op->GetGeometryCSX()->GetPropertyByCoordPriority(lcoord, vPrims, true);
						if (prop == NULL)
							continue;
						CSPropDebyeMaterial* mat = prop->ToDebyeMaterial();
						if (mat == NULL)
							continue;

						double A_l = m_Op->GetEdgeArea(n, lpos) / m_Op->GetEdgeLength(n, lpos);
						int order = mat->GetDispersionOrder();
						if (order > m_PoleCount)
							order = m_PoleCount;

						for (int o = 0; o < order; ++o)
						{
							double d_eps   = mat->GetEpsDeltaWeighted(o, n, lcoord);
							double t_relax = mat->GetEpsRelaxTimeWeighted(o, n, lcoord);
							if ((d_eps <= 0) || (t_relax <= 0))
								continue;
							if (t_relax < DEBYE_MIN_TAU_PER_DT * dT)
							{
								if (!out.warned)
								{
									out.warned = true;
									out.warn_name = mat->GetName();
									out.warn_tau = t_relax;
								}
								continue;
							}
							double C_L = EPS0 * d_eps * A_l;
							lrelax[n][o] = (2.0 * t_relax - dT) / (2.0 * t_relax + dT);
							ldrive[n][o] = C_L * vi / (2.0 * t_relax + dT);
							lS[n] += ldrive[n][o];
							b_pos_on = true;
						}
					}

					if (b_pos_on == false)
						continue;

					for (int n = 0; n < 3; ++n)
					{
						out.v_pos[n].push_back(lpos[n]);
						out.v_solve[n].push_back(1.0 / (1.0 + lS[n]));
						for (int o = 0; o < m_PoleCount; ++o)
						{
							out.v_relax[n][o].push_back(lrelax[n][o]);
							out.v_drive[n][o].push_back(ldrive[n][o]);
						}
					}
				}
			}
		}
	};

	if (nt == 1)
	{
		scanRange(0, 0, numLines[0]);
	}
	else
	{
		std::vector<std::thread> threads;
		threads.reserve(nt - 1);
		for (unsigned int t = 0; t + 1 < nt; ++t)
		{
			const unsigned int xLo = (unsigned int)((size_t)numLines[0] * t / nt);
			const unsigned int xHi = (unsigned int)((size_t)numLines[0] * (t + 1) / nt);
			threads.emplace_back(scanRange, t, xLo, xHi);
		}
		scanRange(nt - 1, (unsigned int)((size_t)numLines[0] * (nt - 1) / nt), numLines[0]);
		for (size_t i = 0; i < threads.size(); ++i)
			threads[i].join();
	}

	for (unsigned int t = 0; t < nt; ++t)
	{
		if (warn_once && tOut[t].warned)
		{
			warn_once = false;
			cerr << "Operator_Ext_DebyeMaterial::BuildExtension(): Warning, "
			     << "relaxation time (" << tOut[t].warn_tau << "s) of material \""
			     << tOut[t].warn_name << "\" needs at least "
			     << DEBYE_MIN_TAU_PER_DT << " timesteps (dT=" << dT
			     << "s), skipping this pole..." << endl;
		}
		for (int n = 0; n < 3; ++n)
		{
			v_pos[n].insert(v_pos[n].end(), tOut[t].v_pos[n].begin(), tOut[t].v_pos[n].end());
			v_solve[n].insert(v_solve[n].end(), tOut[t].v_solve[n].begin(), tOut[t].v_solve[n].end());
			for (int o = 0; o < m_PoleCount; ++o)
			{
				v_relax[n][o].insert(v_relax[n][o].end(), tOut[t].v_relax[n][o].begin(), tOut[t].v_relax[n][o].end());
				v_drive[n][o].insert(v_drive[n][o].end(), tOut[t].v_drive[n][o].begin(), tOut[t].v_drive[n][o].end());
			}
		}
	}

	unsigned int count = v_pos[0].size();
	if (count==0)
		return false; //no active cell, drop this extension

	// The base applies one correction per slot; the implicit solve couples all
	// poles into a single joint correction, so there is exactly one slot and the
	// cell list is shared, not replicated per pole.
	m_Order = 1;
	m_LM_Count.push_back(count);
	m_volt_ADE_On = new bool[1];
	m_curr_ADE_On = new bool[1];
	m_volt_ADE_On[0] = true;
	m_curr_ADE_On[0] = false;

	m_LM_pos = new unsigned int**[1];
	m_LM_pos[0] = new unsigned int*[3];

	v_solve_ADE = new FDTD_FLOAT*[3];
	v_relax_ADE  = new FDTD_FLOAT**[m_PoleCount];
	v_drive_ADE   = new FDTD_FLOAT**[m_PoleCount];
	for (int o=0; o<m_PoleCount; ++o)
	{
		v_relax_ADE[o] = new FDTD_FLOAT*[3];
		v_drive_ADE[o]  = new FDTD_FLOAT*[3];
	}

	for (int n=0; n<3; ++n)
	{
		m_LM_pos[0][n] = new unsigned int[count];
		v_solve_ADE[n]       = new FDTD_FLOAT[count];
		for (unsigned int i=0; i<count; ++i)
		{
			m_LM_pos[0][n][i] = v_pos[n].at(i);
			v_solve_ADE[n][i]       = v_solve[n].at(i);
		}
		for (int o=0; o<m_PoleCount; ++o)
		{
			v_relax_ADE[o][n] = new FDTD_FLOAT[count];
			v_drive_ADE[o][n]  = new FDTD_FLOAT[count];
			for (unsigned int i=0; i<count; ++i)
			{
				v_relax_ADE[o][n][i] = v_relax[n][o].at(i);
				v_drive_ADE[o][n][i]  = v_drive[n][o].at(i);
			}
		}
	}

	return true;
}

Engine_Extension* Operator_Ext_DebyeMaterial::CreateEngineExtention()
{
	return new Engine_Ext_DebyeMaterial(this);
}

void Operator_Ext_DebyeMaterial::ShowStat(std::ostream &ostr)  const
{
	Operator_Extension::ShowStat(ostr);
	ostr << " Debye poles N       \t: " << m_PoleCount << endl;
	ostr << " Active cells        \t: " << m_LM_Count.at(0) << endl;
}
