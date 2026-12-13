/*
*	Copyright (C) 2010 Thorsten Liebig (Thorsten.Liebig@gmx.de)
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

#include <thread>
#include "operator_ext_lorentzmaterial.h"
#include "engine_ext_lorentzmaterial.h"
#include "operator_ext_cylinder.h"
#include "../operator_cylinder.h"

#include "CSPropLorentzMaterial.h"

using std::endl;

Operator_Ext_LorentzMaterial::Operator_Ext_LorentzMaterial(Operator* op) : Operator_Ext_Dispersive(op)
{
	v_int_ADE = NULL;
	v_ext_ADE = NULL;
	i_int_ADE = NULL;
	i_ext_ADE = NULL;

	v_Lor_ADE = NULL;
	i_Lor_ADE = NULL;

	m_curr_Lor_ADE_On = NULL;
	m_volt_Lor_ADE_On = NULL;
}

Operator_Ext_LorentzMaterial::Operator_Ext_LorentzMaterial(Operator* op, Operator_Ext_LorentzMaterial* op_ext) : Operator_Ext_Dispersive(op,op_ext)
{
	v_int_ADE = NULL;
	v_ext_ADE = NULL;
	i_int_ADE = NULL;
	i_ext_ADE = NULL;

	v_Lor_ADE = NULL;
	i_Lor_ADE = NULL;

	m_curr_Lor_ADE_On = NULL;
	m_volt_Lor_ADE_On = NULL;
}

Operator_Ext_LorentzMaterial::~Operator_Ext_LorentzMaterial()
{
	if ((m_curr_Lor_ADE_On==NULL) || (m_volt_Lor_ADE_On==NULL)) // all data already cleaned up or never used
		return;
	for (int i=0;i<m_Order;++i)
	{
		for (int n=0; n<3; ++n)
		{
			if (m_volt_ADE_On[i])
			{
				delete[] v_int_ADE[i][n];
				delete[] v_ext_ADE[i][n];
			}
			if (m_curr_ADE_On[i])
			{
				delete[] i_int_ADE[i][n];
				delete[] i_ext_ADE[i][n];
			}
			if (m_volt_Lor_ADE_On[i])
				delete[] v_Lor_ADE[i][n];
			if (m_curr_Lor_ADE_On[i])
				delete[] i_Lor_ADE[i][n];
		}
		if (m_volt_ADE_On[i])
		{
			delete[] v_int_ADE[i];
			delete[] v_ext_ADE[i];
		}
		if (m_curr_ADE_On[i])
		{
			delete[] i_int_ADE[i];
			delete[] i_ext_ADE[i];
		}
		if (m_volt_Lor_ADE_On[i])
			delete[] v_Lor_ADE[i];
		if (m_curr_Lor_ADE_On[i])
			delete[] i_Lor_ADE[i];
	}
	delete[] v_int_ADE;
	delete[] v_ext_ADE;
	delete[] i_int_ADE;
	delete[] i_ext_ADE;
	v_int_ADE = NULL;
	v_ext_ADE = NULL;
	i_int_ADE = NULL;
	i_ext_ADE = NULL;

	delete[] v_Lor_ADE;
	delete[] i_Lor_ADE;
	v_Lor_ADE = NULL;
	i_Lor_ADE = NULL;

	delete[] m_curr_Lor_ADE_On;
	delete[] m_volt_Lor_ADE_On;
	m_curr_Lor_ADE_On = NULL;
	m_volt_Lor_ADE_On = NULL;
}

Operator_Extension* Operator_Ext_LorentzMaterial::Clone(Operator* op)
{
	return new Operator_Ext_LorentzMaterial(op, this);
}

bool Operator_Ext_LorentzMaterial::BuildExtension()
{
	double dT = m_Op->GetTimestep();
	unsigned int pos[] = {0,0,0};
	double coord[3];
	unsigned int numLines[3] = {m_Op->GetNumberOfLines(0,true),m_Op->GetNumberOfLines(1,true),m_Op->GetNumberOfLines(2,true)};
	CSPropLorentzMaterial* mat = NULL;

	bool b_pos_on;
	std::vector<unsigned int> v_pos[3];

	// drude material parameter
	double w_plasma,t_relax;
	double L_D[3], C_D[3];
	double R_D[3], G_D[3];
	std::vector<double> v_int[3];
	std::vector<double> v_ext[3];
	std::vector<double> i_int[3];
	std::vector<double> i_ext[3];

	//additional Dorentz material parameter
	double w_Lor_Pol;
	double C_L[3];
	double L_L[3];
	std::vector<double> v_Lor[3];
	std::vector<double> i_Lor[3];

	m_Order = 0;
	std::vector<CSProperties*> LD_props = m_Op->CSX->GetPropertyByType(CSProperties::LORENTZMATERIAL);
	for (size_t n=0;n<LD_props.size();++n)
	{
		CSPropLorentzMaterial* LorMat = dynamic_cast<CSPropLorentzMaterial*>(LD_props.at(n));
		if (LorMat==NULL)
			return false; //sanity check, this should not happen
		if (LorMat->GetDispersionOrder()>m_Order)
			m_Order=LorMat->GetDispersionOrder();
	}
	m_LM_pos = new unsigned int**[m_Order];

	m_volt_ADE_On = new bool[m_Order];
	m_curr_ADE_On = new bool[m_Order];
	m_volt_Lor_ADE_On = new bool[m_Order];
	m_curr_Lor_ADE_On = new bool[m_Order];

	v_int_ADE = new FDTD_FLOAT**[m_Order];
	v_ext_ADE = new FDTD_FLOAT**[m_Order];
	i_int_ADE = new FDTD_FLOAT**[m_Order];
	i_ext_ADE = new FDTD_FLOAT**[m_Order];

	v_Lor_ADE = new FDTD_FLOAT**[m_Order];
	i_Lor_ADE = new FDTD_FLOAT**[m_Order];

	for (int order=0;order<m_Order;++order)
	{
		m_volt_ADE_On[order]=false;
		m_curr_ADE_On[order]=false;

		m_volt_Lor_ADE_On[order]=false;
		m_curr_Lor_ADE_On[order]=false;

		for (int n=0;n<3;++n)
		{
			v_pos[n].clear();

			v_int[n].clear();
			v_ext[n].clear();
			i_int[n].clear();
			i_ext[n].clear();

			v_Lor[n].clear();
			i_Lor[n].clear();
		}

		unsigned int nt = m_Op->GetSetupThreads();
		if (nt < 1) nt = 1;
		if (nt > numLines[0]) nt = numLines[0];

		struct LorThreadOut {
			std::vector<unsigned int> v_pos[3];
			std::vector<double> v_int[3], v_ext[3], i_int[3], i_ext[3], v_Lor[3], i_Lor[3];
			bool volt_ADE_On, curr_ADE_On, volt_Lor_ADE_On, curr_Lor_ADE_On;
			LorThreadOut() : volt_ADE_On(false), curr_ADE_On(false), volt_Lor_ADE_On(false), curr_Lor_ADE_On(false) {}
		};
		std::vector<LorThreadOut> tOut(nt);

		auto scanRange = [&](unsigned int tid, unsigned int xLo, unsigned int xHi) {
			LorThreadOut& out = tOut[tid];
			unsigned int lpos[3];
			double lcoord[3];
			double lL_D[3], lR_D[3], lC_L[3];
			double lC_D[3], lG_D[3], lL_L[3];

			for (lpos[0] = xLo; lpos[0] < xHi; ++lpos[0])
			{
				for (lpos[1] = 0; lpos[1] < numLines[1]; ++lpos[1])
				{
					std::vector<CSPrimitives*> vPrims = m_Op->GetPrimitivesBoundBox(
						lpos[0], lpos[1], -1,
						(CSProperties::PropertyType)(CSProperties::MATERIAL | CSProperties::METAL)
					);
					bool hasLor = false;
					for (size_t p = 0; p < vPrims.size(); ++p)
					{
						if (vPrims[p]->GetProperty() && vPrims[p]->GetProperty()->ToLorentzMaterial())
						{
							hasLor = true;
							break;
						}
					}
					if (!hasLor)
						continue;

					for (lpos[2] = 0; lpos[2] < numLines[2]; ++lpos[2])
					{
						const unsigned int index = lpos[0] + lpos[1] * numLines[0] + lpos[2] * numLines[0] * numLines[1];
						bool lb_pos_on = false;
						for (int n = 0; n < 3; ++n)
						{
							lL_D[n] = 0;
							lR_D[n] = 0;
							lC_L[n] = 0;
							if (m_Op->GetYeeCoords(n, lpos, lcoord, false) == false)
								continue;
							if (m_CC_R0_included && (n == 2) && (lpos[0] == 0))
								lcoord[1] = m_Op->GetDiscLine(1, 0);

							if (m_Op->GetVI(n, lpos[0], lpos[1], lpos[2]) == 0)
								continue;

							CSProperties* prop = m_Op->GetGeometryCSX()->GetPropertyByCoordPriority(lcoord, vPrims, true);
							if (prop == NULL) continue;

							CSPropLorentzMaterial* lmat = prop->ToLorentzMaterial();
							if (lmat)
							{
								double lw_plasma = lmat->GetEpsPlasmaFreqWeighted(order, n, lcoord) * 2 * PI;
								if ((lw_plasma > 0) && (m_Op->EC_C[n][index] > 0))
								{
									lb_pos_on = true;
									out.volt_ADE_On = true;
									lL_D[n] = 1 / (lw_plasma * lw_plasma * m_Op->EC_C[n][index]);
								}
								double lt_relax = lmat->GetEpsRelaxTimeWeighted(order, n, lcoord);
								if ((lt_relax > 0) && (lL_D[n] > 0))
								{
									lR_D[n] = lL_D[n] / lt_relax;
								}
								double lw_Lor_Pol = lmat->GetEpsLorPoleFreqWeighted(order, n, lcoord) * 2 * PI;
								if ((lw_Lor_Pol > 0) && (lL_D[n] > 0))
								{
									out.volt_Lor_ADE_On = true;
									lC_L[n] = 1 / (lw_Lor_Pol * lw_Lor_Pol * lL_D[n]);
								}
							}
						}

						for (int n = 0; n < 3; ++n)
						{
							lC_D[n] = 0;
							lG_D[n] = 0;
							lL_L[n] = 0;
							if (m_Op->GetYeeCoords(n, lpos, lcoord, true) == false)
								continue;
							if (m_Op->GetIV(n, lpos[0], lpos[1], lpos[2]) == 0)
								continue;

							CSProperties* prop = m_Op->GetGeometryCSX()->GetPropertyByCoordPriority(lcoord, vPrims, true);
							if (prop == NULL) continue;

							CSPropLorentzMaterial* lmat = prop->ToLorentzMaterial();
							if (lmat)
							{
								double lw_plasma = lmat->GetMuePlasmaFreqWeighted(order, n, lcoord) * 2 * PI;
								if ((lw_plasma > 0) && (m_Op->EC_L[n][index] > 0))
								{
									lb_pos_on = true;
									out.curr_ADE_On = true;
									lC_D[n] = 1 / (lw_plasma * lw_plasma * m_Op->EC_L[n][index]);
								}
								double lt_relax = lmat->GetMueRelaxTimeWeighted(order, n, lcoord);
								if ((lt_relax > 0) && (lC_D[n] > 0))
								{
									lG_D[n] = lC_D[n] / lt_relax;
								}
								double lw_Lor_Pol = lmat->GetMueLorPoleFreqWeighted(order, n, lcoord) * 2 * PI;
								if ((lw_Lor_Pol > 0) && (lC_D[n] > 0))
								{
									out.curr_Lor_ADE_On = true;
									lL_L[n] = 1 / (lw_Lor_Pol * lw_Lor_Pol * lC_D[n]);
								}
							}
						}

						if (lb_pos_on) //this position has active drude material
						{
							for (unsigned int n = 0; n < 3; ++n)
							{
								out.v_pos[n].push_back(lpos[n]);
								if (lL_D[n] > 0)
								{
									out.v_int[n].push_back((2.0 * lL_D[n] - dT * lR_D[n]) / (2.0 * lL_D[n] + dT * lR_D[n]));
									if (m_CC_R0_included && n == 2 && lpos[0] == 0)
										out.v_ext[n].push_back(dT / (lL_D[n] + dT * lR_D[n] / 2.0) * m_Op_Cyl->m_Cyl_Ext->vi_R0[lpos[2]]);
									else
										out.v_ext[n].push_back(dT / (lL_D[n] + dT * lR_D[n] / 2.0) * m_Op->GetVI(n, lpos[0], lpos[1], lpos[2]));
								}
								else
								{
									out.v_int[n].push_back(1);
									out.v_ext[n].push_back(0);
								}
								if (lC_D[n] > 0)
								{
									out.i_int[n].push_back((2.0 * lC_D[n] - dT * lG_D[n]) / (2.0 * lC_D[n] + dT * lG_D[n]));
									out.i_ext[n].push_back(dT / (lC_D[n] + dT * lG_D[n] / 2.0) * m_Op->GetIV(n, lpos[0], lpos[1], lpos[2]));
								}
								else
								{
									out.i_int[n].push_back(1);
									out.i_ext[n].push_back(0);
								}
								if (lC_L[n] > 0)
									out.v_Lor[n].push_back(dT / lC_L[n] / m_Op->GetVI(n, lpos[0], lpos[1], lpos[2]));
								else
									out.v_Lor[n].push_back(0);
								if (lL_L[n] > 0)
									out.i_Lor[n].push_back(dT / lL_L[n] / m_Op->GetIV(n, lpos[0], lpos[1], lpos[2]));
								else
									out.i_Lor[n].push_back(0);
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
			m_volt_ADE_On[order]     = m_volt_ADE_On[order]     || tOut[t].volt_ADE_On;
			m_curr_ADE_On[order]     = m_curr_ADE_On[order]     || tOut[t].curr_ADE_On;
			m_volt_Lor_ADE_On[order] = m_volt_Lor_ADE_On[order] || tOut[t].volt_Lor_ADE_On;
			m_curr_Lor_ADE_On[order] = m_curr_Lor_ADE_On[order] || tOut[t].curr_Lor_ADE_On;
			for (int n = 0; n < 3; ++n)
			{
				v_pos[n].insert(v_pos[n].end(), tOut[t].v_pos[n].begin(), tOut[t].v_pos[n].end());
				v_int[n].insert(v_int[n].end(), tOut[t].v_int[n].begin(), tOut[t].v_int[n].end());
				v_ext[n].insert(v_ext[n].end(), tOut[t].v_ext[n].begin(), tOut[t].v_ext[n].end());
				i_int[n].insert(i_int[n].end(), tOut[t].i_int[n].begin(), tOut[t].i_int[n].end());
				i_ext[n].insert(i_ext[n].end(), tOut[t].i_ext[n].begin(), tOut[t].i_ext[n].end());
				v_Lor[n].insert(v_Lor[n].end(), tOut[t].v_Lor[n].begin(), tOut[t].v_Lor[n].end());
				i_Lor[n].insert(i_Lor[n].end(), tOut[t].i_Lor[n].begin(), tOut[t].i_Lor[n].end());
			}
		}

		//copy all vectors into the array's
		m_LM_Count.push_back(v_pos[0].size());

		m_LM_pos[order] = new unsigned int*[3];

		if (m_volt_ADE_On[order])
		{
			v_int_ADE[order] = new FDTD_FLOAT*[3];
			v_ext_ADE[order] = new FDTD_FLOAT*[3];
		}
		else
		{
			v_int_ADE[order] = NULL;
			v_ext_ADE[order] = NULL;
		}

		if (m_curr_ADE_On[order])
		{
			i_int_ADE[order] = new FDTD_FLOAT*[3];
			i_ext_ADE[order] = new FDTD_FLOAT*[3];
		}
		else
		{
			i_int_ADE[order] = NULL;
			i_ext_ADE[order] = NULL;
		}

		if (m_volt_Lor_ADE_On[order])
			v_Lor_ADE[order] = new FDTD_FLOAT*[3];
		else
			v_Lor_ADE[order] = NULL;

		if (m_curr_Lor_ADE_On[order])
			i_Lor_ADE[order] = new FDTD_FLOAT*[3];
		else
			i_Lor_ADE[order] = NULL;

		for (int n=0; n<3; ++n)
		{
			m_LM_pos[order][n] = new unsigned int[m_LM_Count.at(order)];
			for (unsigned int i=0; i<m_LM_Count.at(order); ++i)
				m_LM_pos[order][n][i] = v_pos[n].at(i);
			if (m_volt_ADE_On[order])
			{
				v_int_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];
				v_ext_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];

				for (unsigned int i=0; i<m_LM_Count.at(order); ++i)
				{
					v_int_ADE[order][n][i] = v_int[n].at(i);
					v_ext_ADE[order][n][i] = v_ext[n].at(i);
				}
			}
			if (m_curr_ADE_On[order])
			{
				i_int_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];
				i_ext_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];

				for (unsigned int i=0; i<m_LM_Count.at(order); ++i)
				{
					i_int_ADE[order][n][i] = i_int[n].at(i);
					i_ext_ADE[order][n][i] = i_ext[n].at(i);
				}
			}

			if (m_volt_Lor_ADE_On[order])
			{
				v_Lor_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];
				for (unsigned int i=0; i<m_LM_Count.at(order); ++i)
					v_Lor_ADE[order][n][i] = v_Lor[n].at(i);
			}
			if (m_curr_Lor_ADE_On[order])
			{
				i_Lor_ADE[order][n]  = new FDTD_FLOAT[m_LM_Count.at(order)];
				for (unsigned int i=0; i<m_LM_Count.at(order); ++i)
					i_Lor_ADE[order][n][i] = i_Lor[n].at(i);
			}
		}
	}

	return true;
}

Engine_Extension* Operator_Ext_LorentzMaterial::CreateEngineExtention()
{
	Engine_Ext_LorentzMaterial* eng_ext_lor = new Engine_Ext_LorentzMaterial(this);
	return eng_ext_lor;
}

void Operator_Ext_LorentzMaterial::ShowStat(std::ostream &ostr)  const
{
	Operator_Extension::ShowStat(ostr);
	std::string On_Off[2] = {"Off", "On"};
	ostr << " Max. Dispersion Order N = " << m_Order << endl;
	for (int i=0;i<m_Order;++i)
	{
		ostr << " N=" << i << ":\t Active cells\t\t: " << 	m_LM_Count.at(i) << endl;
		ostr << " N=" << i << ":\t Voltage ADE is \t: " << On_Off[m_volt_ADE_On[i]] << endl;
		ostr << " N=" << i << ":\t Voltage Lor-ADE is \t: " << On_Off[m_volt_Lor_ADE_On[i]] << endl;
		ostr << " N=" << i << ":\t Current ADE is \t: " << On_Off[m_curr_ADE_On[i]] << endl;
		ostr << " N=" << i << ":\t Current Lor-ADE is \t: " << On_Off[m_curr_Lor_ADE_On[i]] << endl;
	}
}
