#include "laghos_rom.hpp"
#include "laghos_utils.hpp"

#include "linalg/BasisGenerator.h"
#include "linalg/BasisReader.h"
#include "algo/greedy/GreedyRandomSampler.h"

#include "hyperreduction/DEIM.h"
#include "hyperreduction/GNAT.h"
#include "hyperreduction/QDEIM.h"
#include "hyperreduction/S_OPT.h"
#include "hyperreduction/STSampling.h"

#include "utils/HDFDatabase.h"

using namespace std;


void DMD_Sampler::SampleSolution(const double t, const double dt, Vector const& S)
{
    int snapshot_idx = MaxNumSamples();
    SetStateVariables(S);
    SetStateVariableRates(dt);

    if (rank == 0)
    {
        cout << "X taking sample #" << snapshot_idx << " at t " << t << endl;
    }

    if (t >= tbegin) dmd_X->takeSample(X.GetData(), t);

    if (rank == 0)
    {
        cout << "V taking sample #" << snapshot_idx << " at t " << t << endl;
    }

    if (t >= tbegin) dmd_V->takeSample(V.GetData(), t);

    if (rank == 0)
    {
        cout << "E taking sample #" << snapshot_idx << " at t " << t << endl;
    }

    if (t >= tbegin) dmd_E->takeSample(E.GetData(), t);

    // Write timeSamples to file
    if (rank == 0 && t >= tbegin)
    {
        std::string filename = basename + "/timeSamples.csv";
        std::ofstream outfile(filename, std::ios_base::app);
        outfile << to_string(window) << " " << t << "\n";
        outfile.close();
    }
}

void ROM_Sampler::SampleSolution(const double t, const double dt, const double pd, Vector const& S)
{
    int snapshot_idx = MaxNumSamples();
    SetStateVariables(S);
    SetStateVariableRates(dt);

    const bool sampleX = generator_X->isNextSample(t);

    Vector dSdt;
    if (!sns && rhsBasis)
    {
        dSdt.SetSize(S.Size());
        lhoper->Mult(S, dSdt);
    }

    if (sampleX && !useXV)
    {
        if (rank == 0)
        {
            cout << "X taking sample #" << snapshot_idx << " at t " << t << endl;
        }

        bool addSample;

        if (offsetInit)
        {
            for (int i=0; i<tH1size; ++i)
            {
                Xdiff[i] = X[i] - (*initX)(i);
            }

            addSample = generator_X->takeSample(Xdiff.GetData());
            generator_X->computeNextSampleTime(Xdiff.GetData(), dXdt.GetData(), t);
        }
        else
        {
            addSample = generator_X->takeSample(X.GetData());
            generator_X->computeNextSampleTime(X.GetData(), dXdt.GetData(), t);
        }

        if (writeSnapshots && addSample)
        {
            tSnapX.push_back(t);
            if (pd >= 0.0) pdSnap.push_back(pd);
        }
    }

    const bool sampleV = generator_V->isNextSample(t);

    //TODO: use this, plus generator_Fv->computeNextSampleTime? So far, it seems sampleV == true on every step.
    //const bool sampleFv = generator_Fv->isNextSample(t);

    if (sampleV)
    {
        if (!useVX)
        {
            if (rank == 0)
            {
                cout << "V taking sample #" << snapshot_idx << " at t " << t << endl;
            }

            bool addSample;

            if (offsetInit && Voffset)
            {
                for (int i=0; i<tH1size; ++i)
                {
                    Xdiff[i] = V[i] - (*initV)(i);
                }

                addSample = generator_V->takeSample(Xdiff.GetData());
                generator_V->computeNextSampleTime(Xdiff.GetData(), dVdt.GetData(), t);
            }
            else
            {
                addSample = generator_V->takeSample(V.GetData());
                generator_V->computeNextSampleTime(V.GetData(), dVdt.GetData(), t);
            }

            if (writeSnapshots && addSample)
            {
                tSnapV.push_back(t);
            }
        }

        if (!sns && rhsBasis)
        {
            MFEM_VERIFY(gfH1.Size() == H1size, "");
            for (int i=0; i<H1size; ++i)
                gfH1[i] = dSdt[H1size + i];  // Fv

            gfH1.GetTrueDofs(Xdiff);
            bool addSampleF = generator_Fv->takeSample(Xdiff.GetData());

            if (writeSnapshots && addSampleF)
            {
                tSnapFv.push_back(t);
            }
        }
    }

    const bool sampleE = generator_E->isNextSample(t);

    if (sampleE)
    {
        if (rank == 0)
        {
            cout << "E taking sample #" << snapshot_idx << " at t " << t << endl;
        }

        bool addSample, addSampleF;

        if (offsetInit)
        {
            for (int i=0; i<tL2size; ++i)
            {
                Ediff[i] = E[i] - (*initE)(i);
            }

            addSample = generator_E->takeSample(Ediff.GetData());
            generator_E->computeNextSampleTime(Ediff.GetData(), dEdt.GetData(), t);
        }
        else
        {
            addSample = generator_E->takeSample(E.GetData());
            generator_E->computeNextSampleTime(E.GetData(), dEdt.GetData(), t);
        }

        if (writeSnapshots && addSample)
        {
            tSnapE.push_back(t);
        }

        if (!sns && rhsBasis)
        {
            MFEM_VERIFY(gfL2.Size() == L2size, "");
            for (int i=0; i<L2size; ++i)
                gfL2[i] = dSdt[(2*H1size) + i];  // Fe

            gfL2.GetTrueDofs(Ediff);
            addSampleF = generator_Fe->takeSample(Ediff.GetData());

            if (writeSnapshots && addSampleF)
            {
                tSnapFe.push_back(t);
            }
        }
    }
}

void printSnapshotTime(std::vector<double> const &tSnap, std::string const path, std::string const var, std::string basisIdentifier)
{
    cout << var << " snapshot size: " << tSnap.size() << endl;
    std::ofstream outfile_tSnap(path + var + basisIdentifier);

    outfile_tSnap.precision(std::numeric_limits<double>::max_digits10);
    for (auto const& i: tSnap)
    {
        outfile_tSnap << i << endl;
    }
}

void DMD_Sampler::Finalize(ROM_Options& input)
{
    std::cout << "Creating dmd_X with ef " << input.energyFraction_X << " and rdim " << input.dimX << std::endl;
    dmd_X->train(input.dimX == -1 ? input.energyFraction_X : input.dimX);
    dmd_X->save(basename + "/" + "dmdX" + input.basisIdentifier + "_" + to_string(window));
    std::cout << "Creating dmd_V with ef " << input.energyFraction << " and rdim " << input.dimV << std::endl;
    dmd_V->train(input.dimV == -1 ? input.energyFraction : input.dimV);
    dmd_V->save(basename + "/" + "dmdV" + input.basisIdentifier + "_" + to_string(window));
    std::cout << "Creating dmd_E with ef " << input.energyFraction << " and rdim " << input.dimE << std::endl;
    dmd_E->train(input.dimE == -1 ? input.energyFraction : input.dimE);
    dmd_E->save(basename + "/" + "dmdE" + input.basisIdentifier + "_" + to_string(window));

    delete dmd_X;
    delete dmd_V;
    delete dmd_E;

    finalized = true;
}

// The input pmesh is the parallel, distributed FOM mesh with boundary attributes
// to be copied to smesh. The sample mesh smesh is parallel but not distributed.
// That is, smesh is entirely on the root process. The indices of elements in
// pmesh (necessarily on this rank) contained in smesh are stored in elems.
void MapBoundaryAttributesToSampleMesh(const int rank, const int nprocs,
                                       std::set<int> const& elems,
                                       vector<int> const& allNumLocalElems,
                                       const ParMesh *pmesh, ParMesh *smesh)
{
    const int dim = pmesh->SpaceDimension();

    // First, find the elements of smesh touching its boundary. These elements may
    // or may not be on the boundary of pmesh. All interior elements of smesh are
    // definitely interior to pmesh.

    // Note that this version gathers data from pmesh for all sampled
    // elements in smesh. This could be further optimized by gathering data
    // only from elements on the boundary.

    std::set<int> elemOnBdry;

    Array<int> f2be;

    if (rank == 0)
    {
        const int nbe = smesh->GetNBE();
        // Initialize all boundary attributes to 4, which will denote the
        // boundary elements of smesh that are interior to pmesh.
        for (int i=0; i<nbe; ++i)
            smesh->SetBdrAttribute(i, 4);

        f2be = smesh->GetFaceToBdrElMap();

        MFEM_VERIFY(f2be.Size() == smesh->GetNumFaces(), "");
        // A sample mesh without interior faces is valid.
        MFEM_VERIFY(nbe <= smesh->GetNumFaces(), "");

        for (int e=0; e<smesh->GetNE(); ++e)
        {
            Array<int> faces, ori;
            if (dim == 2)
                smesh->GetElementEdges(e, faces, ori);
            else
                smesh->GetElementFaces(e, faces, ori);

            for (auto f : faces)
            {
                if (f2be[f] >= 0)
                {
                    const int bel = f2be[f];
                    elemOnBdry.insert(e);
                    break;
                }
            }
        }
    }

    vector<int> counts(nprocs);
    vector<int> offsets(nprocs);

    const int numLocalElems = elems.size();
    vector<int> myLocalElems(numLocalElems);

    int cnt = 0;
    for (auto e : elems)
    {
        myLocalElems[cnt] = e;
        cnt++;
    }

    MFEM_VERIFY(cnt == numLocalElems, "");

    // Now that the elements on the boundary of smesh are known, gather vertex
    // coordinates from the sampled elements of pmesh, in order to map vertices
    // on those elements.

    Array<int> vert, faces, ori;
    pmesh->GetElementVertices(0, vert);  // Just getting number of vertices.

    if (dim == 2)
        pmesh->GetElementEdges(0, faces, ori);
    else
        pmesh->GetElementFaces(0, faces, ori);  // Just getting number of faces.

    const int nve = vert.Size();  // Number of vertices per element, assumed constant.
    const int nfe = faces.Size();  // Number of faces per element, assumed constant.
    pmesh->GetFaceVertices(0, vert);  // Just getting number of vertices.
    const int nvf = vert.Size();  // Number of vertices per face, assumed constant.

    if (rank == 0)
    {
        offsets[0] = 0;
        for (int i=0; i<nprocs; ++i)
        {
            counts[i] = dim * nve * allNumLocalElems[i];
            if (i > 0)
                offsets[i] = offsets[i-1] + counts[i-1];
        }
    }

    vector<double> pcrd(dim * nve * numLocalElems);
    vector<int> pvid(nve * numLocalElems);

    vector<int> patt((nfe * (nvf + 1)) * numLocalElems);

    const Array<int> pf2be = pmesh->GetFaceToBdrElMap();

    for (int i=0; i<numLocalElems; ++i)
    {
        const int e = myLocalElems[i];
        pmesh->GetElementVertices(e, vert);
        MFEM_VERIFY(vert.Size() == nve, "All elements must be of the same type.");

        for (int v=0; v<nve; ++v)
        {
            pvid[(i * nve) + v] = vert[v];  // Note that this is a local index.
            const double *vc = pmesh->GetVertex(vert[v]);
            for (int j=0; j<dim; ++j)
                pcrd[(i * dim * nve) + (v * dim) + j] = vc[j];
        }

        Array<int> fvert;
        if (dim == 2)
            pmesh->GetElementEdges(e, faces, ori);
        else
            pmesh->GetElementFaces(e, faces, ori);

        MFEM_VERIFY(faces.Size() == nfe, "");
        for (int j=0; j<nfe; ++j)
        {
            const int f = faces[j];
            const int bel = pf2be[f];
            pmesh->GetFaceVertices(f, fvert);
            MFEM_VERIFY(fvert.Size() == nvf, "");
            for (int k=0; k<nvf; ++k)
                patt[((nfe * (nvf + 1)) * i) + (j * (nvf + 1)) + k] = fvert[k];

            // If it is not a boundary element, use attribute -1.
            const int attr = (bel >= 0) ? pmesh->GetBdrAttribute(bel) : -1;
            patt[((nfe * (nvf + 1)) * i) + (j * (nvf + 1)) + nvf] = attr;
        }
    }

    vector<double> allpcrd;
    if (rank == 0) allpcrd.resize(offsets[nprocs-1] + counts[nprocs-1]);
    MPI_Gatherv(pcrd.data(), pcrd.size(), MPI_DOUBLE, allpcrd.data(), counts.data(),
                offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Also gather vertex indices on the corresponding elements.
    for (int i=0; i<nprocs; ++i)
    {
        counts[i] /= dim;
        offsets[i] /= dim;
    }

    vector<int> allpvid;
    if (rank == 0) allpvid.resize(allpcrd.size() / dim);
    MPI_Gatherv(pvid.data(), pvid.size(), MPI_INT, allpvid.data(), counts.data(),
                offsets.data(), MPI_INT, 0, MPI_COMM_WORLD);

    // Use the element vertex coordinate data in allpcrd and index data in allpvid
    // to map pmesh vertices to smesh vertices. Note that vertex indices in
    // allpvid are local to their rank, so we construct separate maps on each rank.
    // It would be more convenient to use global indices, but constructing them
    // is a more expensive operation.
    vector<std::map<int,int>> vmap(nprocs);

    if (rank == 0)
    {
        Vector diff(dim);
        for (int i=0; i<nprocs; ++i)
        {
            for (int j=0; j<counts[i]; ++j)
            {
                const int pid = allpvid[offsets[i] + j];

                const int selem = (int) ((offsets[i] + j) / nve);

                auto search = elemOnBdry.find(selem);
                if (search == elemOnBdry.end())
                    continue;  // Skip elements not on smesh boundary

                // Find the vertex of element selem of smesh with the same
                // coordinates as pid.

                smesh->GetElementVertices(selem, vert);
                MFEM_VERIFY(vert.Size() == nve, "All elements must be of the same type.");

                int sid = -1;
                for (int v=0; v<nve; ++v)
                {
                    const double *vc = smesh->GetVertex(vert[v]);
                    for (int k=0; k<dim; ++k)
                        diff[k] = vc[k] - allpcrd[(dim*(offsets[i] + j)) + k];

                    if (diff.Norml2() < 1.0e-8)
                    {
                        sid = vert[v];
                        break;
                    }
                }

                MFEM_VERIFY(sid >= 0, "");
                vmap[i][pid] = sid;
            }
        }
    }

    // Now that the vertices are mapped on the elements of interest, gather
    // boundary element attributes, with boundary elements defined by sorted
    // vertex indices.

    for (int i=0; i<nprocs; ++i)
    {
        counts[i] /= nve;
        offsets[i] /= nve;

        // Now counts[i] == allNumLocalElems[i]

        counts[i] *= nfe * (nvf + 1);
        offsets[i] *= nfe * (nvf + 1);
    }

    vector<int> allpatt;
    if (rank == 0) allpatt.resize(offsets[nprocs-1] + counts[nprocs-1]);
    MPI_Gatherv(patt.data(), patt.size(), MPI_INT, allpatt.data(), counts.data(),
                offsets.data(), MPI_INT, 0, MPI_COMM_WORLD);

    // The rest of this function is only for the root process, involving smesh
    // but not pmesh.
    if (rank != 0)
        return;

    // Copy the boundary element attributes to smesh.

    vert.SetSize(nvf);
    Array<int> svert(nvf);
    cnt = 0;
    for (int p=0; p<nprocs; ++p)
    {
        for (int e=0; e<allNumLocalElems[p]; ++e)
        {
            const int selem = cnt;
            auto search = elemOnBdry.find(selem);
            if (search == elemOnBdry.end())
            {
                cnt++;
                continue;  // Skip elements not on smesh boundary
            }

            if (dim == 2)
                smesh->GetElementEdges(selem, faces, ori);
            else
                smesh->GetElementFaces(selem, faces, ori);

            MFEM_VERIFY(faces.Size() == nfe, "");

            // Now counts[p] == nfe * (nvf + 1) * allNumLocalElems[p]
            for (int f=0; f<nfe; ++f)
            {
                const int attr = allpatt[offsets[p] + (e * nfe * (nvf + 1)) + (f * (nvf + 1)) + nvf];
                if (attr > 0)
                {
                    // Set vert to be the sorted smesh vertices corresponding to
                    // the pmesh vertices on this face.
                    for (int i=0; i<nvf; ++i)
                        vert[i] = vmap[p][allpatt[offsets[p] + (e * nfe * (nvf + 1)) + (f * (nvf + 1)) + i]];

                    vert.Sort();

                    // Find the face of smesh element selem with vertices matching vert.
                    int sfi = -1;
                    for (int sf=0; sf<nfe; ++sf)
                    {
                        smesh->GetFaceVertices(faces[sf], svert);
                        MFEM_VERIFY(svert.Size() == nvf, "");
                        svert.Sort();

                        // Compare the sorted arrays vert and svert
                        if (svert == vert)  // See mfem/general/array.hpp for ==
                        {
                            MFEM_VERIFY(sfi == -1, "");
                            sfi = sf;
                        }
                    }

                    MFEM_VERIFY(sfi >= 0, "");
                    const int bel = f2be[faces[sfi]];
                    // Since the boundary attribute is set, this face must be a
                    // boundary element of smesh.
                    MFEM_VERIFY(bel >= 0, "");
                    smesh->SetBdrAttribute(bel, attr);
                }
            }

            cnt++;
        }
    }

    MFEM_VERIFY(cnt == smesh->GetNE(), "");
}

void ROM_Sampler::Finalize(Array<int> &cutoff, ROM_Options& input)
{
    if (writeSnapshots)
    {
        if (!useXV) generator_X->writeSnapshot();
        if (!useVX) generator_V->writeSnapshot();
        generator_E->writeSnapshot();
        if (!sns && rhsBasis)
        {
            generator_Fv->writeSnapshot();
            generator_Fe->writeSnapshot();
        }
    }
    else
    {
        if (!useXV) generator_X->endSamples();
        if (!useVX) generator_V->endSamples();
        generator_E->endSamples();
        if (!sns && rhsBasis)
        {
            generator_Fv->endSamples();
            generator_Fe->endSamples();
        }
    }

    if (rank == 0 && !writeSnapshots)
    {
        if (!useXV)
        {
            cout << "X basis summary output: " << endl;
            BasisGeneratorFinalSummary(generator_X, first_sv, energyFraction_X, cutoff[0], basename + "/" + "rdimX" + input.basisIdentifier);
            PrintSingularValues(rank, basename, "X" + input.basisIdentifier, generator_X);
        }

        if (!useVX)
        {
            cout << "V basis summary output: " << endl;
            BasisGeneratorFinalSummary(generator_V, first_sv, energyFraction, cutoff[1], basename + "/" + "rdimV" + input.basisIdentifier);
            PrintSingularValues(rank, basename, "V" + input.basisIdentifier, generator_V);
        }

        cout << "E basis summary output: " << endl;
        BasisGeneratorFinalSummary(generator_E, first_sv, energyFraction, cutoff[2], basename + "/" + "rdimE" + input.basisIdentifier);
        PrintSingularValues(rank, basename, "E" + input.basisIdentifier, generator_E);

        if (!sns && rhsBasis)
        {
            cout << "Fv basis summary output: " << endl;
            BasisGeneratorFinalSummary(generator_Fv, 0, energyFraction, cutoff[3], basename + "/" + "rdimFv" + input.basisIdentifier);

            cout << "Fe basis summary output: " << endl;
            BasisGeneratorFinalSummary(generator_Fe, 0, energyFraction, cutoff[4], basename + "/" + "rdimFe" + input.basisIdentifier);
        }
    }

    if (rank == 0 && writeSnapshots)
    {
        std::string path_tSnap = basename + "/param" + std::to_string(parameterID) + "_tSnap";

        printSnapshotTime(tSnapX, path_tSnap, "X", input.basisIdentifier);
        printSnapshotTime(tSnapV, path_tSnap, "V", input.basisIdentifier);
        printSnapshotTime(tSnapE, path_tSnap, "E", input.basisIdentifier);

        if (!sns && rhsBasis)
        {
            printSnapshotTime(tSnapFv, path_tSnap, "Fv", input.basisIdentifier);
            printSnapshotTime(tSnapFe, path_tSnap, "Fe", input.basisIdentifier);
        }

        if (pdSnap.size() > 0)
        {
            std::string path_pdSnap = basename + "/param" + std::to_string(parameterID) + "_pdSnap";
            printSnapshotTime(pdSnap, path_pdSnap, "X", input.basisIdentifier);
        }
    }

    if (spaceTime)
    {
        finalNumSamples = generator_X->getTemporalBasis()->numRows();
        // TODO: this is a lot of checks, for debugging. Maybe these should be removed later.
        MFEM_VERIFY(finalNumSamples == MaxNumSamples(), "bug");
        MFEM_VERIFY(finalNumSamples == generator_V->getTemporalBasis()->numRows() + VTos, "bug");
        MFEM_VERIFY(finalNumSamples == generator_E->getTemporalBasis()->numRows(), "bug");
        MFEM_VERIFY(finalNumSamples == generator_Fv->getTemporalBasis()->numRows(), "bug");
        MFEM_VERIFY(finalNumSamples == generator_Fe->getTemporalBasis()->numRows() + VTos, "bug");
    }

    delete generator_X;
    delete generator_V;
    delete generator_E;

    if (!sns && rhsBasis)
    {
        delete generator_Fv;
        delete generator_Fe;
    }

    finalized = true;
}

std::shared_ptr<CAROM::Matrix> ReadBasisROM(const int rank, const std::string filename, const int vectorSize, int& dim)
{
    CAROM::BasisReader reader(filename);
    std::shared_ptr<CAROM::Matrix> basis;
    if (dim == -1)
    {
        basis = reader.getSpatialBasis();
    }
    else
    {
        basis = reader.getSpatialBasis(dim);
    }

    MFEM_VERIFY(basis->numRows() == vectorSize, "");

    if (rank == 0)
        cout << "Read basis " << filename << " of dimension " << basis->numColumns() << endl;

    return basis;
}

std::shared_ptr<CAROM::Matrix> ReadTemporalBasisROM(const int rank, const std::string filename, int& temporalSize, int& dim)
{
    CAROM::BasisReader reader(filename);
    std::shared_ptr<CAROM::Matrix> basis;

    // The size of basis is (number of time samples) x (basis dimension), and it is a distributed matrix.
    // In libROM, a Matrix is always distributed row-wise. In this case, the global matrix is on each process.
    if (dim == -1)
    {
        basis = reader.getTemporalBasis();
    }
    else
    {
        basis = reader.getTemporalBasis(dim);
    }
    temporalSize = basis->numRows();

    if (rank == 0)
        cout << "Read temporal basis " << filename << " of dimension " << basis->numColumns() << endl;

    return basis;
}

CAROM::Matrix* MultBasisROM(const int rank, const std::string filename, const int vectorSize, const int rowOS, int& dim,
                            hydrodynamics::LagrangianHydroOperator *lhoper, const int var)
{
    std::shared_ptr<CAROM::Matrix> A = ReadBasisROM(rank, filename, vectorSize, dim);
    CAROM::Matrix *S = new CAROM::Matrix(A->numRows(), A->numColumns(), A->distributed());
    Vector Bej(A->numRows());
    Vector MBej(A->numRows());

    for (int j=0; j<S->numColumns(); ++j)
    {
        for (int i=0; i<S->numRows(); ++i)
            Bej[i] = (*A)(i,j);

        if (var == 1)
            lhoper->MultMv(Bej, MBej);
        else if (var == 2)
            lhoper->MultMe(Bej, MBej);
        else
            MFEM_ABORT("Invalid input");

        for (int i=0; i<S->numRows(); ++i)
            (*S)(i,j) = MBej[i];
    }

    return S;
}

ROM_Basis::ROM_Basis(ROM_Options const& input, MPI_Comm comm_, const double sFactorX, const double sFactorV,
                     const std::vector<double> *timesteps)
    : comm(comm_), rdimx(input.dimX), rdimv(input.dimV), rdime(input.dimE), rdimfv(input.dimFv), rdimfe(input.dimFe),
      numSamplesX(input.sampX), numSamplesV(input.sampV), numSamplesE(input.sampE),
      numTimeSamplesV(input.tsampV), numTimeSamplesE(input.tsampE),
      use_sns(input.SNS),  offsetInit(input.useOffset),
      offsetType(input.offsetType),
      absorbOffset((input.hyperreductionSamplingType == eqp_energy)
                   && !input.useOffset
                   && (input.offsetType == saveLoadOffset
                       || input.offsetType == interpolateOffset)),
      combineOffset((input.hyperreductionSamplingType == eqp)
                    && input.useOffset
                    && input.offsetType == interpolateOffset
                    && input.spaceTimeMethod == no_space_time),
      hyperreduce(input.hyperreduce), hyperreduce_prep(input.hyperreduce_prep),
      useGramSchmidt(input.GramSchmidt), lhoper(input.FOMoper),
      RK2AvgFormulation(input.RK2AvgSolver), basename(*input.basename), initSamples_basename(input.initSamples_basename),
      testing_parameter_basename(*input.testing_parameter_basename), hyperreduce_basename(*input.hyperreduce_basename),
      mergeXV(input.mergeXV), useXV(input.useXV), useVX(input.useVX), Voffset(!input.useXV && !input.useVX && !input.mergeXV),
      energyFraction_X(input.energyFraction_X), basisIdentifier(input.basisIdentifier),
      hyperreductionSamplingType(input.hyperreductionSamplingType), spaceTimeMethod(input.spaceTimeMethod),
      spaceTime(input.spaceTimeMethod != no_space_time), VTos(input.VTos)
{
    MFEM_VERIFY(!(input.useXV && input.useVX) && !(input.useXV && input.mergeXV) && !(input.useVX && input.mergeXV), "");

    // Energy-conserving EQP requires a zero velocity offset (v_os = 0,
    // condition 1 of the conservation theorem).
    // Offsets may still be used: the online LiftToSampleMesh adds them
    // back, and the energy and position offsets cancel in the energy
    // difference, so only the velocity offset must vanish.
    // For offset runs with offsetType useInitialState this means the
    // initial velocity must be zero (true for e.g. the Sedov problem).
    // This is enforced below, once initV has been read.

    if (useXV) rdimx = rdimv;
    if (useVX) rdimv = rdimx;

    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &rank);
    Array<int> nH1(nprocs);

    if (spaceTime || !hyperreduce)
    {
        tH1size = input.H1FESpace->GetTrueVSize();
        tL2size = input.L2FESpace->GetTrueVSize();
        H1size = input.H1FESpace->GetVSize();
        L2size = input.L2FESpace->GetVSize();
        gfH1 = new ParGridFunction(input.H1FESpace);
        gfL2 = new ParGridFunction(input.L2FESpace);

        Array<int> osH1(nprocs+1);
        Array<int> osL2(nprocs+1);
        MPI_Allgather(&tH1size, 1, MPI_INT, osH1.GetData(), 1, MPI_INT, comm);
        MPI_Allgather(&tL2size, 1, MPI_INT, osL2.GetData(), 1, MPI_INT, comm);

        for (int i=nprocs-1; i>=0; --i)
        {
            nH1[i] = osH1[i];
            osH1[i+1] = osH1[i];
            osL2[i+1] = osL2[i];
        }

        osH1[0] = 0;
        osL2[0] = 0;

        osH1.PartialSum();
        osL2.PartialSum();

        rowOffsetH1 = osH1[rank];
        rowOffsetL2 = osL2[rank];

        fH1 = new CAROM::Vector(tH1size, true);
        fL2 = new CAROM::Vector(tL2size, true);

        mfH1.SetSize(tH1size);
        mfL2.SetSize(tL2size);

        ReadSolutionBases(input, input.window);
        if (spaceTime)
        {
            ReadTemporalBases(input.window);
        }

        if (hyperreduce_prep && rank == 0)
        {
            writeNum(rdimx, basename + "/" + "rdimx" + "_" + to_string(input.window));
            writeNum(rdimv, basename + "/" + "rdimv" + "_" + to_string(input.window));
            writeNum(rdime, basename + "/" + "rdime" + "_" + to_string(input.window));
        }
    }
    else if (rank == 0 && !spaceTime)  // TODO: read/write this for spaceTime case?
    {
        readNum(rdimx, basename + "/" + "rdimx" + "_" + to_string(input.window));
        readNum(rdimv, basename + "/" + "rdimv" + "_" + to_string(input.window));
        readNum(rdime, basename + "/" + "rdime" + "_" + to_string(input.window));
    }

    if (mergeXV)
    {
        // Update number of samples based on changed rdimx and rdimv.
        numSamplesX = sFactorX * rdimx;
        numSamplesV = sFactorV * rdimv;
    }

    rX = new CAROM::Vector(rdimx, false);
    rV = new CAROM::Vector(rdimv, false);
    rE = new CAROM::Vector(rdime, false);

    if (RK2AvgFormulation)
    {
        rX2 = new CAROM::Vector(rdimx, false);
        rV2 = new CAROM::Vector(rdimv, false);
        rE2 = new CAROM::Vector(rdime, false);
    }

    if (hyperreduce)
    {
        if (rank == 0)
        {
            readSP(input, input.window); // TODO: in space-time case, hangs in parallel!
        }
        if (!spaceTime) return;
    }

    if (offsetInit || spaceTime)
    {
        initX = new CAROM::Vector(tH1size, true);
        initV = new CAROM::Vector(tH1size, true);
        initE = new CAROM::Vector(tL2size, true);
    }

    if (offsetInit)
    {
        std::string path_init = testing_parameter_basename + "/ROMoffset" +
                                input.basisIdentifier + "/init";

        if (input.offsetType == useInitialState)
        {
            cout << "Reading: " << path_init << endl;

            // Read initial offset in the restore phase or online phase
            initX->read(path_init + "X0");
            initV->read(path_init + "V0");
            initE->read(path_init + "E0");

            cout << "Read init vectors X, V, E with norms " << initX->norm()
                 << ", " << initV->norm() << ", " << initE->norm() << endl;
        }
        else if (input.restore || input.offsetType == saveLoadOffset)
        {
            cout << "Reading: " << path_init << endl;

            // Read window dependent offsets in the restore phase or in the online phase
            initX->read(path_init + "X" + std::to_string(input.window));
            initV->read(path_init + "V" + std::to_string(input.window));
            initE->read(path_init + "E" + std::to_string(input.window));

            cout << "Read init vectors X, V, E with norms " << initX->norm()
                 << ", " << initV->norm() << ", " << initE->norm() << endl;
        }
        else if (input.offsetType == interpolateOffset)
        {
            // Interpolate and save window dependent offsets in the online phase
            InterpolateOffsets(input, input.window);
        }

        // Energy-conserving EQP conserves energy only when the velocity
        // offset vanishes (v_os = 0, condition 1 of the theorem).
        // The position and energy offsets cancel in the energy difference
        // and are allowed, but a nonzero velocity offset injects a
        // spurious v_os^T F energy source, so reject it here.
        if (hyperreductionSamplingType == eqp_energy)
            MFEM_VERIFY(initV->norm() < 1.0e-12,
                        "Energy-conserving EQP requires a zero velocity "
                        "offset (v_os = 0).");
    }

    if (hyperreduce_prep)
    {
        if (rank == 0) cout << "start preprocessing hyper-reduction\n";
        StopWatch preprocessHyperreductionTimer;
        preprocessHyperreductionTimer.Start();
        SetupHyperreduction(input.H1FESpace, input.L2FESpace, nH1, input.window, timesteps, input);
        preprocessHyperreductionTimer.Stop();
        if (rank == 0) cout << "Elapsed time for hyper-reduction preprocessing: "
                                << preprocessHyperreductionTimer.RealTime() << " sec\n";
    }

    if (spaceTime && hyperreduce)
    {
        // TODO: include in preprocessHyperreductionTimer?
        SetSpaceTimeInitialGuess(input);
    }
}

void ROM_Basis::ProjectFromPreviousWindow(ROM_Options const& input, Vector& romS,
        int window, int rdimxPrev, int rdimvPrev, int rdimePrev)
{
    MFEM_VERIFY(rank == 0 && window > 0, "");

    BwinX.reset(new CAROM::Matrix(rdimx, rdimxPrev, false));
    BwinV.reset(new CAROM::Matrix(rdimv, rdimvPrev, false));
    BwinE.reset(new CAROM::Matrix(rdime, rdimePrev, false));

    BwinX->read(basename + "/" + "BwinX" + "_" + to_string(window));
    BwinV->read(basename + "/" + "BwinV" + "_" + to_string(window));
    BwinE->read(basename + "/" + "BwinE" + "_" + to_string(window));

    CAROM::Vector romS_oldX(rdimxPrev, false);
    CAROM::Vector romS_oldV(rdimvPrev, false);
    CAROM::Vector romS_oldE(rdimePrev, false);
    CAROM::Vector romS_X(rdimx, false);
    CAROM::Vector romS_V(rdimv, false);
    CAROM::Vector romS_E(rdime, false);

    for (int i=0; i<rdimxPrev; ++i)
        romS_oldX(i) = romS[i];

    for (int i=0; i<rdimvPrev; ++i)
        romS_oldV(i) = romS[rdimxPrev + i];

    for (int i=0; i<rdimePrev; ++i)
        romS_oldE(i) = romS[rdimxPrev + rdimvPrev + i];

    BwinX->mult(romS_oldX, romS_X);
    BwinV->mult(romS_oldV, romS_V);
    BwinE->mult(romS_oldE, romS_E);

    // Kinetic-energy renormalization at the window transition.
    // The mass-weighted projection romS_V = BwinV romS_oldV drops the part
    // of the outgoing velocity not captured by the new basis, so the
    // kinetic energy KE = 0.5|romS_V|^2 jumps down by exactly that
    // truncated residual (the bases are mass-orthonormal, Mhat = I).
    // Rescaling the projected velocity coordinates by a single scalar
    // restores |romS_V| to the pre-transition |romS_oldV|, so KE is
    // conserved to round-off across the transition.
    // Internal energy is already exactly preserved (1_E lies in both
    // spans), so this fully removes the cross-window energy jump.
    // This is gated on absorbOffset so the BEQP/global-IC paths are
    // untouched.
    if (absorbOffset)
    {
        const double nrmVprev = romS_oldV.norm();
        const double nrmVproj = romS_V.norm();
        // Skip the rescaling if the projected velocity is degenerate, as
        // the scale factor is then undefined.
        if (nrmVproj >= 1.0e-15)
            romS_V *= nrmVprev / nrmVproj;
    }

    if (offsetInit && (input.offsetType == interpolateOffset || input.offsetType == saveLoadOffset))
    {
        BtInitDiffX = new CAROM::Vector(rdimx, false);
        BtInitDiffV = new CAROM::Vector(rdimv, false);
        BtInitDiffE = new CAROM::Vector(rdime, false);

        BtInitDiffX->read(testing_parameter_basename + "/" + "BtInitDiffX" + "_" + to_string(window));
        BtInitDiffV->read(testing_parameter_basename + "/" + "BtInitDiffV" + "_" + to_string(window));
        BtInitDiffE->read(testing_parameter_basename + "/" + "BtInitDiffE" + "_" + to_string(window));

        romS_X += *BtInitDiffX;
        romS_V += *BtInitDiffV;
        romS_E += *BtInitDiffE;
    }

    romS.SetSize(rdimx + rdimv + rdime);

    for (int i=0; i<rdimx; ++i)
        romS[i] = romS_X(i);

    for (int i=0; i<rdimv; ++i)
        romS[rdimx + i] = romS_V(i);

    for (int i=0; i<rdime; ++i)
        romS[rdimx + rdimv + i] = romS_E(i);
}

void ROM_Basis::Init(ROM_Options const& input, Vector const& S)
{
    if ((offsetInit || spaceTime) && !input.restore && input.offsetType == useInitialState && input.window == 0)
    {
        std::string path_init = testing_parameter_basename + "/ROMoffset" + input.basisIdentifier + "/init";

        // Compute and save offset in the online phase for the initial window in the useInitialState mode
        Vector X, V, E;

        for (int i=0; i<H1size; ++i)
        {
            (*gfH1)(i) = S[i];
        }
        gfH1->GetTrueDofs(X);
        for (int i=0; i<tH1size; ++i)
        {
            (*initX)(i) = X[i];
        }

        for (int i=0; i<H1size; ++i)
        {
            (*gfH1)(i) = S[H1size+i];
        }
        gfH1->GetTrueDofs(V);
        for (int i=0; i<tH1size; ++i)
        {
            (*initV)(i) = V[i];
        }

        for (int i=0; i<L2size; ++i)
        {
            (*gfL2)(i) = S[2*H1size+i];
        }
        gfL2->GetTrueDofs(E);
        for (int i=0; i<tL2size; ++i)
        {
            (*initE)(i) = E[i];
        }

        if (!spaceTime)
        {
            initX->write(path_init + "X" + std::to_string(input.window));
            initV->write(path_init + "V" + std::to_string(input.window));
            initE->write(path_init + "E" + std::to_string(input.window));
        }
    }

    if ((offsetInit || spaceTime) && hyperreduce_prep)
    {
        // Compute and save offset restricted on sample mesh in the online hyperreduction preparation phase for all windows
        GatherOffsetsSP(*initX, *initV, *initE, initXsp, initVsp, initEsp);
    }
}

void ROM_Basis::GatherOffsetsSP(CAROM::Vector const& osX,
                                CAROM::Vector const& osV,
                                CAROM::Vector const& osE,
                                CAROM::Vector *&Xsp, CAROM::Vector *&Vsp,
                                CAROM::Vector *&Esp) const
{
    CAROM::Matrix FOMX0(tH1size, 2, true);

    for (int i=0; i<tH1size; ++i)
    {
        FOMX0(i,0) = osX(i);
        FOMX0(i,1) = osV(i);
    }

    CAROM::Matrix FOME0(tL2size, 1, true);

    for (int i=0; i<tL2size; ++i)
    {
        FOME0(i,0) = osE(i);
    }

    CAROM::Matrix spX0mat(rank == 0 ? size_H1_sp : 1, 2, false);
    CAROM::Matrix spE0mat(rank == 0 ? size_L2_sp : 1, 1, false);

    smm->GatherDistributedMatrixRows("X", FOMX0, 2, spX0mat);
    smm->GatherDistributedMatrixRows("E", FOME0, 1, spE0mat);

    if (rank == 0)
    {
        Xsp = new CAROM::Vector(size_H1_sp, false);
        Vsp = new CAROM::Vector(size_H1_sp, false);
        Esp = new CAROM::Vector(size_L2_sp, false);
        for (int i=0; i<size_H1_sp; ++i)
        {
            (*Xsp)(i) = spX0mat(i,0);
            (*Vsp)(i) = spX0mat(i,1);
        }
        for (int i=0; i<size_L2_sp; ++i)
        {
            (*Esp)(i) = spE0mat(i,0);
        }
    }
}

// cp = a x b
void CrossProduct3D(Vector const& a, Vector const& b, Vector& cp)
{
    cp[0] = (a[1]*b[2]) - (a[2]*b[1]);
    cp[1] = (a[2]*b[0]) - (a[0]*b[2]);
    cp[2] = (a[0]*b[1]) - (a[1]*b[0]);
}

// Set attributes 1/2/3 corresponding to fixed-x/y/z boundaries.
void SetBdryAttrForVelocity(ParMesh *pmesh)
{
    for (int b=0; b<pmesh->GetNBE(); ++b)
    {
        Element *belem = pmesh->GetBdrElement(b);
        Array<int> vert;
        belem->GetVertices(vert);
        MFEM_VERIFY(vert.Size() > 2, "");

        Vector normal(3);

        Vector t1(3);
        Vector t2(3);

        for (int i=0; i<3; ++i)
        {
            t1[i] = pmesh->GetVertex(vert[0])[i] - pmesh->GetVertex(vert[1])[i];
            t2[i] = pmesh->GetVertex(vert[2])[i] - pmesh->GetVertex(vert[1])[i];
        }

        CrossProduct3D(t1, t2, normal);

        const double s = normal.Norml2();
        MFEM_VERIFY(s > 1.0e-8, "");

        normal /= s;

        int attr = -1;

        {   // Verify that the normal is in the direction of a Cartesian axis.
            const double tol = 1.0e-8;
            const double al1 = fabs(normal[0]) + fabs(normal[1]) + fabs(normal[2]);
            MFEM_VERIFY(fabs(al1 - 1.0) < tol, "");
            bool axisFound = false;

            if (fabs(1.0 - fabs(normal[0])) < tol)
                attr = 1;
            else if (fabs(1.0 - fabs(normal[1])) < tol)
                attr = 2;
            else if (fabs(1.0 - fabs(normal[2])) < tol)
                attr = 3;
        }

        MFEM_VERIFY(attr > 0, "");

        belem->SetAttribute(attr);
    }

    pmesh->SetAttributes();
}

// Set attributes 1/2/3 corresponding to fixed-x/y/z boundaries on a 2D or 3D ParMesh
// with boundaries aligned with Cartesian axes.
void SetBdryAttrForVelocity_Cartesian(ParMesh *pmesh)
{
    const int dim = pmesh->Dimension();

    // First set minimum and maximum coordinates, locally then globally.
    MFEM_VERIFY(pmesh->GetNV() > 0 && (dim == 2 || dim == 3), "");

    double xmin[dim], xmax[dim];
    for (int i=0; i<dim; ++i)
    {
        xmin[i] = pmesh->GetVertex(0)[i];
        xmax[i] = xmin[i];
    }

    for (int v=1; v<pmesh->GetNV(); ++v)
    {
        for (int i=0; i<dim; ++i)
        {
            xmin[i] = std::min(pmesh->GetVertex(v)[i], xmin[i]);
            xmax[i] = std::max(pmesh->GetVertex(v)[i], xmax[i]);
        }
    }

    {   // Globally reduce
        double local[dim];
        for (int i=0; i<dim; ++i)
            local[i] = xmin[i];

        MPI_Allreduce(local, xmin, dim, MPI_DOUBLE, MPI_MIN, pmesh->GetComm());

        for (int i=0; i<dim; ++i)
            local[i] = xmax[i];

        MPI_Allreduce(local, xmax, dim, MPI_DOUBLE, MPI_MAX, pmesh->GetComm());
    }

    for (int b=0; b<pmesh->GetNBE(); ++b)
    {
        Element *belem = pmesh->GetBdrElement(b);
        Array<int> vert;
        belem->GetVertices(vert);
        MFEM_VERIFY(vert.Size() > 1, "");

        Vector normal(dim);

        if (dim == 3)
        {
            Vector t1(dim);
            Vector t2(dim);

            for (int i=0; i<dim; ++i)
            {
                t1[i] = pmesh->GetVertex(vert[0])[i] - pmesh->GetVertex(vert[1])[i];
                t2[i] = pmesh->GetVertex(vert[2])[i] - pmesh->GetVertex(vert[1])[i];
            }

            CrossProduct3D(t1, t2, normal);
        }
        else
        {
            normal[0] = -(pmesh->GetVertex(vert[0])[1] - pmesh->GetVertex(vert[1])[1]);  // -tangent_y
            normal[1] = (pmesh->GetVertex(vert[0])[0] - pmesh->GetVertex(vert[1])[0]);  // tangent_x
        }

        {
            const double s = normal.Norml2();
            MFEM_VERIFY(s > 1.0e-8, "");

            normal /= s;
        }

        int attr = -1;

        const double tol = 1.0e-8;

        {   // Verify that the normal is in the direction of a Cartesian axis.
            const double al1 = fabs(normal[0]) + fabs(normal[1]) + (dim == 3 ? fabs(normal[2]) : 0);
            MFEM_VERIFY(fabs(al1 - 1.0) < tol, "");
            bool axisFound = false;

            if (fabs(1.0 - fabs(normal[0])) < tol)
                attr = 1;
            else if (fabs(1.0 - fabs(normal[1])) < tol)
                attr = 2;
            else if (dim == 3 && fabs(1.0 - fabs(normal[2])) < tol)
                attr = 3;
        }

        MFEM_VERIFY(attr > 0 && attr < dim+1, "");

        bool onBoundary = true;
        {
            const double xd0 = pmesh->GetVertex(vert[0])[attr-1];

            for (int j=0; j<vert.Size(); ++j)
            {
                const double xd = pmesh->GetVertex(vert[j])[attr-1];
                if (fabs(xd - xmin[attr-1]) > tol && fabs(xmax[attr-1] - xd) > tol)  // specific to Cartesian-aligned domains
                    onBoundary = false;

                if (j > 0 && fabs(xd - xd0) > tol)
                    onBoundary = false;
            }
        }

        if (onBoundary)
            belem->SetAttribute(attr);
        else
            belem->SetAttribute(10);
    }

    pmesh->SetAttributes();
}

// The CAROM::Matrix pointers in snapshots should be deleted by the caller.
void LoadParametricSnapshots(const int nsets, const std::string *basename,
                             const std::string& varName,
                             const int window,
                             std::vector<const CAROM::Matrix*> & snapshots)
{
    for (int paramID = 0; paramID < nsets; ++paramID)
    {
        std::string snapshot_filename = *basename + "/mparam" +
                                        std::to_string(paramID) + "_var" + varName +
                                        std::to_string(window) + "_snapshot";

        CAROM::Matrix* mat = new CAROM::Matrix();
        mat->read(snapshot_filename);

        snapshots.push_back(mat);
    }
}

void ROM_Basis::SetStateFromTrueDOFs(Vector const& x, Vector const& v,
                                     Vector const& e, Vector & S,
                                     const CAROM::Vector *osX,
                                     const CAROM::Vector *osV,
                                     const CAROM::Vector *osE)
{
    MFEM_VERIFY(S.Size() == 2*H1size + L2size, "");
    MFEM_VERIFY(x.Size() == tH1size, "");
    MFEM_VERIFY(v.Size() == tH1size, "");
    MFEM_VERIFY(e.Size() == tL2size, "");

    // The snapshots are window-dependent deviations (state minus the
    // window offset), so the offset must be added back to recover the
    // whole physical state at which the EQP force is evaluated.
    // For the energy-conserving EQP the online run is offset-free
    // (offsetInit is false), but the absorbed per-window offset is still
    // loaded, so add it back here as well (absorbOffset).
    const bool addOffset = offsetInit || absorbOffset;

    // Use the given offsets if any (per training parameter), else the
    // member offsets.
    const CAROM::Vector *offX = osX ? osX : initX;
    const CAROM::Vector *offV = osV ? osV : initV;
    const CAROM::Vector *offE = osE ? osE : initE;

    // Set X component of S
    mfH1 = x;
    if (addOffset)
    {
        for (int i=0; i<tH1size; ++i)
        {
            mfH1[i] += (*offX)(i);
        }
    }

    gfH1->SetFromTrueDofs(mfH1);

    for (int i=0; i<H1size; ++i)
    {
        S[i] = (*gfH1)[i];
    }

    // Set V component of S
    mfH1 = v;
    if (addOffset)
    {
        for (int i=0; i<tH1size; ++i)
        {
            mfH1[i] += (*offV)(i);
        }
    }

    gfH1->SetFromTrueDofs(mfH1);

    for (int i=0; i<H1size; ++i)
    {
        S[H1size + i] = (*gfH1)[i];
    }

    // Set E component of S
    mfL2 = e;
    if (addOffset)
    {
        for (int i=0; i<tL2size; ++i)
        {
            mfL2[i] += (*offE)(i);
        }
    }

    gfL2->SetFromTrueDofs(mfL2);

    for (int i=0; i<L2size; ++i)
    {
        S[(2 * H1size) + i] = (*gfL2)[i];
    }
}

bool ROM_Basis::UseParamOffsets(const int nsets) const
{
    // The NNLS snapshots of training parameter p are deviations from p's
    // own window offset, so that offset must be added back.
    // Only interpolateOffset stores offsets per parameter.
    // Other offset types store a single offset, which is exact only for
    // a single training parameter.
    if (!(offsetInit || absorbOffset)) return false;
    if (offsetType == interpolateOffset) return true;

    MFEM_VERIFY(nsets == 1, "EQP with offsets and multiple training "
                "parameters requires -rostype interpolate.");
    return false;
}

void ROM_Basis::ReadParamOffsets(const int paramID, const int window,
                                 CAROM::Vector& osX, CAROM::Vector& osV,
                                 CAROM::Vector& osE) const
{
    // Window 0 offsets are written offline, the others by the merge.
    const std::string path_init = GetParamOffsetPath(paramID) + "init";

    osX.read(path_init + "X" + std::to_string(window));
    osV.read(path_init + "V" + std::to_string(window));
    osE.read(path_init + "E" + std::to_string(window));
}

std::string ROM_Basis::GetParamOffsetPath(const int paramID) const
{
    return basename + "/ROMoffset" + basisIdentifier + "/param" +
           std::to_string(paramID) + "_";
}

void ROM_Basis::WriteParamOffsetData(const int nparam,
                                     const int window) const
{
    // These quantities are linear in the window offsets.
    // Those of the online parameter are therefore the same combination of
    // the training parameters' quantities as its offsets are of theirs.
    MFEM_VERIFY(combineOffset, "");

    const std::string w = std::to_string(window);

    CAROM::Vector osX(tH1size, true);
    CAROM::Vector osV(tH1size, true);
    CAROM::Vector osE(tL2size, true);
    CAROM::Vector prevX(tH1size, true);
    CAROM::Vector prevV(tH1size, true);
    CAROM::Vector prevE(tL2size, true);

    for (int p=0; p<nparam; ++p)
    {
        const std::string path = GetParamOffsetPath(p);
        ReadParamOffsets(p, window, osX, osV, osE);

        std::unique_ptr<CAROM::Vector> BXtV0 = basisX->transposeMult(osV);
        BXtV0->write(path + "BXt_initV" + w);

        CAROM::Vector *Xsp = NULL;
        CAROM::Vector *Vsp = NULL;
        CAROM::Vector *Esp = NULL;
        GatherOffsetsSP(osX, osV, osE, Xsp, Vsp, Esp);
        if (rank == 0)
        {
            Xsp->write(path + "initXsp_" + w);
            Vsp->write(path + "initVsp_" + w);
            Esp->write(path + "initEsp_" + w);
        }
        delete Xsp;
        delete Vsp;
        delete Esp;

        if (window > 0)
        {
            ReadParamOffsets(p, window - 1, prevX, prevV, prevE);
            WriteOffsetDiff(prevX, prevV, prevE, osX, osV, osE, path, window);
        }
    }
}

void ROM_Basis::CombineParamVectors(std::string const& name,
                                    std::string const& outfile) const
{
    CAROM::Vector sum(1, false);
    CAROM::Vector vp(1, false);

    for (int param=0; param<paramID_list.size(); ++param)
    {
        vp.read(GetParamOffsetPath(paramID_list[param]) + name);
        if (param == 0)
        {
            sum.setSize(vp.dim());
            for (int i=0; i<sum.dim(); ++i)
                sum(i) = 0.0;
        }
        MFEM_VERIFY(vp.dim() == sum.dim(), "");

        for (int i=0; i<sum.dim(); ++i)
            sum(i) += coeff_list[param] * vp(i);
    }

    sum.write(outfile);
}

void ROM_Basis::CombineParamOffsetData(const int window) const
{
    // The weights were set by InterpolateOffsets.
    MFEM_VERIFY(combineOffset && paramID_list.size() > 0, "");

    const std::string w = std::to_string(window);
    const std::string path = testing_parameter_basename + "/";

    CombineParamVectors("BXt_initV" + w, path + "ROMoffset" +
                        basisIdentifier + "/BXt_initV" + w);

    for (std::string var : {"X", "V", "E"})
    {
        if (window > 0)
        {
            const std::string diff = "BtInitDiff" + var + "_" + w;
            CombineParamVectors(diff, path + diff);
        }

        // The sample mesh lives on rank 0.
        if (rank == 0)
        {
            const std::string init = "init" + var + "sp_" + w;
            CombineParamVectors(init, path + init);
        }
    }
}

void ROM_Basis::SetupHyperreduction(ParFiniteElementSpace *H1FESpace,
                                    ParFiniteElementSpace *L2FESpace,
                                    Array<int>& nH1, const int window,
                                    const std::vector<double> *timesteps,
                                    ROM_Options const& input)
{
    ParMesh *pmesh = H1FESpace->GetParMesh();

    const int fomH1size = H1FESpace->GlobalTrueVSize();
    const int fomL2size = L2FESpace->GlobalTrueVSize();

    vector<int> num_sample_dofs_per_procE(nprocs);

    std::set<int> elemsEQP;
    if (isEQP(hyperreductionSamplingType))
    {
        std::vector<const CAROM::Matrix*> parametricSnapshotsX,
            parametricSnapshotsV, parametricSnapshotsE;

        if (input.skipNNLS) return;

        LoadParametricSnapshots(input.numOfflineParameters, input.basename, "X",
                                input.window, parametricSnapshotsX);
        LoadParametricSnapshots(input.numOfflineParameters, input.basename, "V",
                                input.window, parametricSnapshotsV);
        LoadParametricSnapshots(input.numOfflineParameters, input.basename, "E",
                                input.window, parametricSnapshotsE);

        if (hyperreductionSamplingType == eqp_energy)
            SetupEQP_En_Force(parametricSnapshotsX, parametricSnapshotsV,
                              parametricSnapshotsE, basisV, basisE, input,
                              elemsEQP);
        else
            SetupEQP_Force(parametricSnapshotsX, parametricSnapshotsV,
                           parametricSnapshotsE, basisV, basisE, input,
                           elemsEQP);

        for (auto snapshot : parametricSnapshotsX)
            delete snapshot;
        for (auto snapshot : parametricSnapshotsV)
            delete snapshot;
        for (auto snapshot : parametricSnapshotsE)
            delete snapshot;

        numSamplesV = 0;

        std::unique_ptr<CAROM::Matrix> BXtBV = basisX->transposeMult(*basisV);
        BXtBV->write(GetRuleBasename() + "/BXtBV" +
                     std::to_string(input.window));

        // An absorbed velocity offset is a column of basisV.
        if (!absorbOffset)
        {
            std::unique_ptr<CAROM::Vector> BXtV0 =
                basisX->transposeMult(*initV);
            BXtV0->write(testing_parameter_basename + "/ROMoffset" +
                         input.basisIdentifier + "/BXt_initV" +
                         std::to_string(input.window));
        }

        numSamplesE = elemsEQP.size();  // Local number of samples
        MPI_Allgather(&numSamplesE, 1, MPI_INT, num_sample_dofs_per_procE.data(),
                      1, MPI_INT, comm);

        // Set the global number of samples
        numSamplesE = 0;
        for (auto ns : num_sample_dofs_per_procE)
            numSamplesE += ns;

        MFEM_VERIFY(numSamplesE < fomL2size, "");
    }

    numSamplesX = 0;
    vector<int> sample_dofs_X(numSamplesX);
    vector<int> num_sample_dofs_per_procX(nprocs);
    BsinvX.reset(nullptr);

    numSamplesV = std::min(fomH1size, numSamplesV);
    vector<int> sample_dofs_V(numSamplesV);
    vector<int> num_sample_dofs_per_procV(nprocs);

    if (spaceTime || isEQP(hyperreductionSamplingType))
        BsinvV.reset(nullptr);
    else
        BsinvV.reset(new CAROM::Matrix(numSamplesV, rdimfv, false));

    numSamplesE = std::min(fomL2size, numSamplesE);
    vector<int> sample_dofs_E(numSamplesE);
    BsinvE.reset(spaceTime ? nullptr : new CAROM::Matrix(numSamplesE, rdimfe, false));

    if (rank == 0)
    {
        cout << "number of samples for velocity: " << numSamplesV << "\n";
        cout << "number of samples for energy  : " << numSamplesE << "\n";
    }

    // Read the initial samples from file
    // TODO: window-dependent initialization is not supported yet.

    int numInitSamplesV = 0;
    initSamplesV.clear();
    std::string initSamplesV_filename = hyperreduce_basename + "/" + initSamples_basename + "V.csv";
    std::ifstream initSamplesV_infile(initSamplesV_filename);
    if (initSamplesV_infile.is_open())
    {
        std::string sample_str;
        while (std::getline(initSamplesV_infile, sample_str))
        {
            initSamplesV.push_back(std::stoi(sample_str));
            numInitSamplesV++;
            if (numInitSamplesV >= numSamplesV) break;
        }
    }

    int numInitSamplesE = 0;
    initSamplesE.clear();
    std::string initSamplesE_filename = hyperreduce_basename + "/" + initSamples_basename + "E.csv";
    std::ifstream initSamplesE_infile(initSamplesE_filename);
    if (initSamplesE_infile.is_open())
    {
        std::string sample_str;
        while (std::getline(initSamplesE_infile, sample_str))
        {
            initSamplesE.push_back(std::stoi(sample_str));
            numInitSamplesE++;
            if (numInitSamplesE >= numSamplesE) break;
        }
    }

    if (rank == 0)
    {
        cout << "number of prescribed samples for velocity: " << numInitSamplesV << "\n";
        cout << "number of prescribed samples for energy  : " << numInitSamplesE << "\n";
    }

    // Perform DEIM, GNAT, or QDEIM to find sample DOF's.

    if (spaceTime)
    {
        MFEM_VERIFY(temporalSize == tbasisFv->numRows(), "");
        MFEM_VERIFY(temporalSize == tbasisFe->numRows() + VTos, "");

        MFEM_VERIFY(numTimeSamplesV < temporalSize, "");
        MFEM_VERIFY(numTimeSamplesE < temporalSize, "");

        std::vector<int> t_samples_V(numTimeSamplesV);
        std::vector<int> t_samples_E(numTimeSamplesE);

        const bool excludeFinalTimeSample = true;

        CAROM::Matrix sampledSpatialBasisV(numSamplesV, basisFv->numColumns(), false); // TODO: distributed
        CAROM::Matrix sampledSpatialBasisE(numSamplesE, basisFe->numColumns(), false); // TODO: distributed

        CAROM::SpaceTimeSampling(*basisFv, *tbasisFv, rdimfv, t_samples_V, sample_dofs_V.data(),
                                 num_sample_dofs_per_procV.data(), sampledSpatialBasisV, rank, nprocs,
                                 numTimeSamplesV, numSamplesV, excludeFinalTimeSample);

        CAROM::SpaceTimeSampling(*basisFe, *tbasisFe, rdimfe, t_samples_E, sample_dofs_E.data(),
                                 num_sample_dofs_per_procE.data(), sampledSpatialBasisE, rank, nprocs,
                                 numTimeSamplesE, numSamplesE, excludeFinalTimeSample);

        CAROM::Matrix *sampledSpatialBasisX = NULL;
        if (spaceTimeMethod == gnat_lspg)
        {
            sampledSpatialBasisX = new CAROM::Matrix(numSamplesV, basisV->numColumns(), false); // TODO: distributed
            std::vector<int> t_samples_X(numTimeSamplesV);
            sample_dofs_X.resize(numSamplesV);
            CAROM::SpaceTimeSampling(*basisV, *tbasisV, rdimv, t_samples_X, sample_dofs_X.data(),
                                     num_sample_dofs_per_procX.data(), *sampledSpatialBasisX, rank, nprocs,
                                     numTimeSamplesV, numSamplesV, excludeFinalTimeSample);

            for (int i=0; i<nprocs; ++i)
                num_sample_dofs_per_procX[i] = 0;
        }

        // Shift Fe time samples by VTos
        // TODO: should the shift be in t_samples_E or just mergedTimeSamples?
        for (int i=0; i<numTimeSamplesE; ++i)
            t_samples_E[i] = t_samples_E[i] + VTos;

        // Merge time samples for Fv and Fe
        std::set<int> mergedTimeSamples;
        for (int i=0; i<numTimeSamplesV; ++i)
            mergedTimeSamples.insert(t_samples_V[i]);

        for (int i=0; i<numTimeSamplesE; ++i)
            mergedTimeSamples.insert(t_samples_E[i]);

        timeSamples.resize(mergedTimeSamples.size());
        int cnt = 0;
        for (auto s : mergedTimeSamples)
        {
            mfem::out << rank << ": Time sample " << cnt << ": " << s << '\n';
            timeSamples[cnt++] = s;
        }

        {
            // Write timeSamples to file
            std::string filename = basename + "/timeSamples.csv";
            std::ofstream outfile(filename);
            for (int i=0; i<mergedTimeSamples.size(); ++i)
                outfile << timeSamples[i] << "\n";

            outfile.close();
        }

        BsinvV.reset(new CAROM::Matrix(timeSamples.size() * numSamplesV, rdimfv, false));
        BsinvE.reset(new CAROM::Matrix(timeSamples.size() * numSamplesE, rdimfe, false));

        GetSampledSpaceTimeBasis(timeSamples, *tbasisFv, sampledSpatialBasisV, *BsinvV);
        GetSampledSpaceTimeBasis(timeSamples, *tbasisFe, sampledSpatialBasisE, *BsinvE);

        if (spaceTimeMethod == gnat_lspg)
        {
            // Use V basis for hyperreduction of the RHS of the equation of motion dX/dt = V, although it is linear.
            // Also use V samples, which are actually for Fv.
            // TODO: can fewer samples be used here, or does it matter (would it improve speed)?
            BsinvX.reset(new CAROM::Matrix(timeSamples.size() * numSamplesV, rdimv, false));
            GetSampledSpaceTimeBasis(timeSamples, *tbasisV, *sampledSpatialBasisX, *BsinvX);
            delete sampledSpatialBasisX;
        }

        // TODO: BsinvV and BsinvE are already set by CAROM::SpaceTimeSampling for their own time samples, which is useless
        // after merging time samples. Now we have to construct them for the merged time samples, so the initial computation
        // is wasted and should be disabled by an input flag to CAROM::SpaceTimeSampling.

        MFEM_VERIFY(timesteps != NULL && timesteps->size() == temporalSize-1, "");
        {
            std::vector<double> RK4scaling(temporalSize-1);
            for (int i=0; i<temporalSize-1; ++i)
            {
                const double ti = (i == 0) ? t_initial : (*timesteps)[i-1];
                const double h = (*timesteps)[i] - ti;
                RK4scaling[i] = h * (1.0 + (0.5 * h) + (h * h / 6.0) + (h * h * h / 24.0));
            }

            if (!(spaceTimeMethod == gnat_lspg || spaceTimeMethod == coll_lspg))
            {
                // TODO: remove these SpaceTimeProduct calls?
                // TODO: set arguments based on whether VTos == 1
#ifdef STXV
                PiXtransPiV = SpaceTimeProduct(*basisV, *tbasisV, *basisV, *tbasisV, &RK4scaling, true, true, true);
#else
                PiXtransPiV = SpaceTimeProduct(*basisX, *tbasisX, *basisV, *tbasisV, &RK4scaling, false, true, true);
#endif
            }
        }

        if (!(spaceTimeMethod == gnat_lspg || spaceTimeMethod == coll_lspg))
        {
            // TODO: remove these SpaceTimeProduct calls?
            // TODO: set arguments based on whether VTos == 1
#ifdef STXV
            PiXtransPiX = SpaceTimeProduct(*basisV, *tbasisV, *basisX, *tbasisX, NULL, true, false, false, true);
            PiXtransPiXlag = SpaceTimeProduct(*basisV, *tbasisV, *basisX, *tbasisX, NULL, true, false, true, false);
#else
            PiXtransPiX = SpaceTimeProduct(*basisX, *tbasisX, *basisX, *tbasisX, NULL, false, false, false, true);
            PiXtransPiXlag = SpaceTimeProduct(*basisX, *tbasisX, *basisX, *tbasisX, NULL, false, false, true, false);
#endif

            PiVtransPiFv = SpaceTimeProduct(*basisV, *tbasisV, *basisFv, *tbasisFv, NULL, true, false);
            PiEtransPiFe = SpaceTimeProduct(*basisE, *tbasisE, *basisFe, *tbasisFe, NULL, false, true);

            MFEM_VERIFY(PiVtransPiFv->numRows() == rdimv && PiVtransPiFv->numColumns() == rdimfv, "");
            MFEM_VERIFY(PiEtransPiFe->numRows() == rdime && PiEtransPiFe->numColumns() == rdimfe, "");
        }
    }
    else if (isEQP(hyperreductionSamplingType))
    {
        // Artificially set 1 DOF per element as a sample in the L2 space for E.
        vector<int> localSamples(num_sample_dofs_per_procE[rank]);

        int cnt = 0;
        for (auto e : elemsEQP)
        {
            Array<int> dofs;
            L2FESpace->GetElementDofs(e, dofs);
            localSamples[cnt] = dofs[0];
            cnt++;
        }

        MFEM_VERIFY(cnt == num_sample_dofs_per_procE[rank], "");
        vector<int> offsets(nprocs);
        offsets[0] = 0;
        for (int i=1; i<nprocs; ++i)
            offsets[i] = offsets[i-1] + num_sample_dofs_per_procE[i-1];

        MPI_Allgatherv(localSamples.data(), num_sample_dofs_per_procE[rank],
                       MPI_INT, sample_dofs_E.data(),
                       num_sample_dofs_per_procE.data(),
                       offsets.data(), MPI_INT, MPI_COMM_WORLD);

        // No H1 samples for V
        for (int i=0; i<nprocs; ++i)
            num_sample_dofs_per_procV[i] = 0;
    }
    else // not spaceTime and not EQP
    {
        if (hyperreductionSamplingType == qdeim)
        {
            CAROM::QDEIM(*basisFv,
                         rdimfv,
                         sample_dofs_V,
                         num_sample_dofs_per_procV,
                         *BsinvV,
                         rank,
                         nprocs,
                         numSamplesV);

            CAROM::QDEIM(*basisFe,
                         rdimfe,
                         sample_dofs_E,
                         num_sample_dofs_per_procE,
                         *BsinvE,
                         rank,
                         nprocs,
                         numSamplesE);
        }
        else if (hyperreductionSamplingType == sopt)
        {
            CAROM::S_OPT(*basisFv,
                         rdimfv,
                         sample_dofs_V,
                         num_sample_dofs_per_procV,
                         *BsinvV,
                         rank,
                         nprocs,
                         numSamplesV,
                         &initSamplesV);

            CAROM::S_OPT(*basisFe,
                         rdimfe,
                         sample_dofs_E,
                         num_sample_dofs_per_procE,
                         *BsinvE,
                         rank,
                         nprocs,
                         numSamplesE,
                         &initSamplesE);
        }
        else
        {
            CAROM::GNAT(*basisFv,
                        rdimfv,
                        sample_dofs_V,
                        num_sample_dofs_per_procV,
                        *BsinvV,
                        rank,
                        nprocs,
                        numSamplesV,
                        &initSamplesV);

            CAROM::GNAT(*basisFe,
                        rdimfe,
                        sample_dofs_E,
                        num_sample_dofs_per_procE,
                        *BsinvE,
                        rank,
                        nprocs,
                        numSamplesE,
                        &initSamplesE);
        }
    }

    // Construct sample mesh
    const int nspaces = 2;
    std::vector<ParFiniteElementSpace*> fespace(nspaces);
    fespace[0] = H1FESpace;
    fespace[1] = L2FESpace;

    // This creates sample_pmesh, sp_H1_space, and sp_L2_space only on rank 0.
    smm = new CAROM::SampleMeshManager(fespace);

    vector<int> sample_dofs_empty;  // Variables have no sample DOFs.
    vector<int> num_sample_dofs_per_proc_empty;
    num_sample_dofs_per_proc_empty.assign(nprocs, 0);

    smm->RegisterSampledVariable("X", 0, sample_dofs_empty, num_sample_dofs_per_proc_empty); // X
    smm->RegisterSampledVariable("V", 0, sample_dofs_empty, num_sample_dofs_per_proc_empty); // V
    smm->RegisterSampledVariable("E", 1, sample_dofs_empty, num_sample_dofs_per_proc_empty); // E

    smm->RegisterSampledVariable("Fv", 0, sample_dofs_V, num_sample_dofs_per_procV); // Fv
    smm->RegisterSampledVariable("Fe", 1, sample_dofs_E, num_sample_dofs_per_procE); // Fe

    smm->ConstructSampleMesh();

    ParFiniteElementSpace *sp_H1_space = (rank == 0) ? smm->GetSampleFESpace(0) : NULL;
    ParFiniteElementSpace *sp_L2_space = (rank == 0) ? smm->GetSampleFESpace(1) : NULL;

    if (rank == 0)
    {
        size_H1_sp = sp_H1_space->GetTrueVSize();
        size_L2_sp = sp_L2_space->GetTrueVSize();

        sample_pmesh = smm->GetSampleMesh();
    }

    if (isEQP(hyperreductionSamplingType))
    {
        MapBoundaryAttributesToSampleMesh(rank, nprocs, elemsEQP,
                                          num_sample_dofs_per_procE,
                                          pmesh, sample_pmesh);
    }

    if (rank == 0)
    {
        if (!isEQP(hyperreductionSamplingType))
            SetBdryAttrForVelocity_Cartesian(sample_pmesh);

        BXsp = new CAROM::Matrix(size_H1_sp, rdimx, false);
        BVsp = new CAROM::Matrix(size_H1_sp, rdimv, false);
        BEsp = new CAROM::Matrix(size_L2_sp, rdime, false);

        spX = new CAROM::Vector(size_H1_sp, false);
        spV = new CAROM::Vector(size_H1_sp, false);
        spE = new CAROM::Vector(size_L2_sp, false);

        sX = numSamplesX == 0 ? NULL : new CAROM::Vector(numSamplesX, false);
        sV = numSamplesV == 0 ? NULL : new CAROM::Vector(numSamplesV, false);
        sE = new CAROM::Vector(numSamplesE, false);

        BFvsp = new CAROM::Matrix(size_H1_sp, rdimfv, false);
        BFesp = new CAROM::Matrix(size_L2_sp, rdimfe, false);
    }

    // This gathers only to rank 0.
    smm->GatherDistributedMatrixRows("X", *basisX, rdimx, *BXsp);
    smm->GatherDistributedMatrixRows("V", *basisV, rdimv, *BVsp);
    smm->GatherDistributedMatrixRows("E", *basisE, rdime, *BEsp);

    if (isEQP(hyperreductionSamplingType)) return;

    smm->GatherDistributedMatrixRows("Fv", *basisFv, rdimfv, *BFvsp);
    smm->GatherDistributedMatrixRows("Fe", *basisFe, rdimfe, *BFesp);
}

void ROM_Basis::ComputeReducedMatrices(bool sns1)
{
    if (!spaceTime && rank == 0)
    {
        // Compute reduced matrix BsinvX = BXsp^T BVsp
        BsinvX = BXsp->transposeMult(*BVsp);

        if (offsetInit)
        {
            BX0 = BXsp->transposeMult(*initVsp);
            MFEM_VERIFY(BX0->dim() == rdimx, "");
        }

        if (!sns1)
        {
            // Compute reduced matrix BsinvV = (BVsp^T BFvsp BsinvV^T)^T = BsinvV BFvsp^T BVsp
            std::unique_ptr<CAROM::Matrix> prod1 = BFvsp->transposeMult(*BVsp);
            BsinvV = BsinvV->mult(*prod1);

            // Compute reduced matrix BsinvE = (BEsp^T BFesp BsinvE^T)^T = BsinvE BFesp^T BEsp
            prod1 = BFesp->transposeMult(*BEsp);
            BsinvE = BsinvE->mult(*prod1);
        }

        if (RK2AvgFormulation)
        {
            const std::unique_ptr<const CAROM::Matrix> prodX = BXsp->transposeMult(*BXsp);
            BXXinv = prodX->inverse();

            const std::unique_ptr<const CAROM::Matrix> prodV = BVsp->transposeMult(*BVsp);
            BVVinv = prodV->inverse();

            const std::unique_ptr<const CAROM::Matrix> prodE = BEsp->transposeMult(*BEsp);
            BEEinv = prodE->inverse();
        }
    }
}

void ROM_Basis::ApplyEssentialBCtoInitXsp(Array<int> const& ess_tdofs)
{
    if (rank != 0 || !offsetInit)
        return;

    for (int i=0; i<ess_tdofs.Size(); ++i)
    {
        (*initXsp)(ess_tdofs[i]) = 0.0;
    }
}

int ROM_Basis::SolutionSize() const
{
    return rdimx + rdimv + rdime;
}

int ROM_Basis::SolutionSizeSP() const
{
    return (2*size_H1_sp) + size_L2_sp;
}

int ROM_Basis::SolutionSizeFOM() const
{
    return (2*H1size) + L2size;  // full size, not true DOF size
}

void ROM_Basis::EnrichEnergyBasisWithUnit()
{
    // Append the unit-energy vector 1_E to the energy basis as a new
    // column, increasing the reduced energy dimension by one.
    // For the partition-of-unity L2 basis used here, the coefficient
    // vector of the constant unit function is all ones.
    // The mass orthonormalization is performed separately afterwards.
    const int newdim = rdime + 1;
    std::shared_ptr<CAROM::Matrix> enriched =
        std::make_shared<CAROM::Matrix>(tL2size, newdim, true);

    for (int i=0; i<tL2size; ++i)
    {
        for (int j=0; j<rdime; ++j)
            (*enriched)(i, j) = (*basisE)(i, j);

        (*enriched)(i, rdime) = 1.0;
    }

    basisE = enriched;
    rdime = newdim;

    if (rank == 0)
        cout << "Appended unit-energy column to energy basis, rdime = "
             << rdime << endl;
}

void ROM_Basis::AppendColumn(std::shared_ptr<CAROM::Matrix>& basisMat,
                             const CAROM::Vector& col)
{
    // Append col as a new last column of basisMat, returning an
    // enlarged matrix with one extra column.
    // The reduced dimension is bumped by the caller; the subsequent
    // (mass) Gram-Schmidt orthonormalizes the augmented basis.
    const int nrows = basisMat->numRows();
    const int ncols = basisMat->numColumns();
    MFEM_VERIFY(col.dim() == nrows, "AppendColumn: size mismatch.");

    std::shared_ptr<CAROM::Matrix> enriched =
        std::make_shared<CAROM::Matrix>(nrows, ncols + 1, true);

    for (int i=0; i<nrows; ++i)
    {
        for (int j=0; j<ncols; ++j)
            (*enriched)(i, j) = (*basisMat)(i, j);

        (*enriched)(i, ncols) = col(i);
    }

    basisMat = enriched;
}

void ROM_Basis::InterpolateOffsets(ROM_Options const& input,
                                   const int window)
{
    // Linear moving least squares interpolation of the training
    // parameters' window offsets to the online parameter.
    // Offsets that are linear in -bef are reproduced exactly, inside and
    // outside the training range.
    // The result is stored in initX, initV, initE and saved.
    std::string path_init = testing_parameter_basename + "/ROMoffset" +
                            input.basisIdentifier + "/init";

    std::ifstream infile_offlineParam(basename + "/offline_param" +
                                      input.basisIdentifier + ".csv");
    MFEM_VERIFY(infile_offlineParam.is_open(),
                "Offline parameter record file does not exist.");
    std::string line;
    std::vector<std::string> words;
    std::getline(infile_offlineParam, line);
    int true_idx = -1;
    bool only_bef = true;
    double s0 = 0.0;
    double s1 = 0.0;

    paramID_list.clear();
    coeff_list.clear();

    // Compute the inverse signed distances from the online parameter to
    // each offline parameter
    while (std::getline(infile_offlineParam, line))
    {
        split_line(line, words);
        paramID_list.push_back(std::stoi(words[0]));
        const double drho = input.rhoFactor - atof(words[1].c_str());
        const double dbef = input.blast_energyFactor -
                            atof(words[2].c_str());
        const double daf = input.atwoodFactor - atof(words[3].c_str());
        // The record keeps 6 significant digits.
        if (fabs(drho) > 1.0e-5 * fabs(input.rhoFactor) ||
            fabs(daf) > 1.0e-5 * fabs(input.atwoodFactor))
        {
            only_bef = false;
        }
        if (dbef == 0.0)
        {
            true_idx = coeff_list.size();
        }
        const double rinv = (dbef == 0.0) ? 0.0 : 1.0 / dbef;
        s0 += rinv * rinv;
        s1 += rinv;
        coeff_list.push_back(rinv);
    }
    infile_offlineParam.close();

    // Determine the coefficients with respect to the offline parameters
    // The coefficients sum to one and reproduce the online parameter.
    // They are negative for some parameters when extrapolating.
    const int nparam = paramID_list.size();
    const double denom = nparam * s0 - s1 * s1;
    MFEM_VERIFY(nparam == 1 || only_bef,
                "Offset interpolation supports only varying -bef.");
    MFEM_VERIFY(nparam == 1 || true_idx >= 0 ||
                denom > 1.0e-12 * nparam * s0,
                "Offline parameters must be distinct.");
    for (int param=0; param<nparam; ++param)
    {
        if (true_idx >= 0)
        {
            coeff_list[param] = (param == true_idx) ? 1.0 : 0.0;
        }
        else if (nparam == 1)
        {
            coeff_list[param] = 1.0;
        }
        else
        {
            coeff_list[param] *= (nparam * coeff_list[param] - s1) / denom;
        }
    }

    // Compute and save the interpolated offset
    for (int i=0; i<tH1size; ++i)
        (*initX)(i) = 0;
    for (int i=0; i<tH1size; ++i)
        (*initV)(i) = 0;
    for (int i=0; i<tL2size; ++i)
        (*initE)(i) = 0;

    CAROM::Vector initX_off(tH1size, true);
    CAROM::Vector initV_off(tH1size, true);
    CAROM::Vector initE_off(tL2size, true);

    for (int param=0; param<paramID_list.size(); ++param)
    {
        // paramID_off = 0, 1, 2, ...
        int paramID_off = paramID_list[param];
        std::string path_init_off = basename + "/ROMoffset" +
                                    input.basisIdentifier + "/param" +
                                    std::to_string(paramID_off) + "_init";

        initX_off.read(path_init_off + "X" + std::to_string(window));
        initV_off.read(path_init_off + "V" + std::to_string(window));
        initE_off.read(path_init_off + "E" + std::to_string(window));

        for (int i=0; i<tH1size; ++i)
            (*initX)(i) += coeff_list[param] * initX_off(i);
        for (int i=0; i<tH1size; ++i)
            (*initV)(i) += coeff_list[param] * initV_off(i);
        for (int i=0; i<tL2size; ++i)
            (*initE)(i) += coeff_list[param] * initE_off(i);
    }
    initX->write(path_init + "X" + std::to_string(window));
    initV->write(path_init + "V" + std::to_string(window));
    initE->write(path_init + "E" + std::to_string(window));

    cout << "Interpolated init vectors X, V, E with norms "
         << initX->norm() << ", " << initV->norm() << ", "
         << initE->norm() << endl;
}

void ROM_Basis::LoadAbsorptionOffsets(const int paramID, const int window)
{
    // Load the per-window offsets for column absorption.
    // This is needed even though the online run is offset-free
    // (offsetInit is false), so it is decoupled from the offset machinery.
    if (initX == 0) initX = new CAROM::Vector(tH1size, true);
    if (initV == 0) initV = new CAROM::Vector(tH1size, true);
    if (initE == 0) initE = new CAROM::Vector(tL2size, true);

    if (offsetType == interpolateOffset)
    {
        ReadParamOffsets(paramID, window, *initX, *initV, *initE);
    }
    else
    {
        // saveLoadOffset: the window first samples saved by the merge.
        std::string path_init = testing_parameter_basename + "/ROMoffset" +
                                basisIdentifier + "/init";

        initX->read(path_init + "X" + std::to_string(window));
        initV->read(path_init + "V" + std::to_string(window));
        initE->read(path_init + "E" + std::to_string(window));
    }

    // norm() is collective on distributed vectors.
    // It must be called on all ranks.
    const double normX = initX->norm();
    const double normV = initV->norm();
    const double normE = initE->norm();

    if (rank == 0)
        cout << "Loaded absorption offsets X, V, E of training parameter "
             << paramID << " with norms " << normX << ", " << normV << ", "
             << normE << endl;
}

double ROM_Basis::MassInnerProduct(const int var, const CAROM::Matrix* basisMat,
                                   const int id1, const int id2)
{
    // Compute the mass-induced inner product of columns id1 and id2 of
    // basisMat, i.e. b_{id1}^T M b_{id2}, in a distributed manner.
    // MultMv returns true-dof, parallel-assembled values; MultMe is
    // element-local but L2 is discontinuous (VSize == true size).
    // The MFEM parallel InnerProduct performs the cross-rank reduction.
    double inner_prod = 0.0;

    if (var == 0)  // position: plain Euclidean inner product (no mass)
    {
        Vector vi(tH1size), vj(tH1size);
        for (int i=0; i<tH1size; ++i)
        {
            vj[i] = (*basisMat)(i, id1);
            vi[i] = (*basisMat)(i, id2);
        }
        inner_prod = InnerProduct(comm, vi, vj);
    }
    else if (var == 1)  // velocity
    {
        Vector vi(tH1size), vj(tH1size), Mvj(tH1size);
        for (int i=0; i<tH1size; ++i)
        {
            vj[i] = (*basisMat)(i, id1);
            vi[i] = (*basisMat)(i, id2);
        }
        lhoper->MultMv(vj, Mvj);
        inner_prod = InnerProduct(comm, vi, Mvj);
    }
    else if (var == 2)  // energy
    {
        MFEM_VERIFY(L2size == tL2size, "");
        Vector ei(tL2size), ej(tL2size), Mej(tL2size);
        for (int i=0; i<tL2size; ++i)
        {
            ej[i] = (*basisMat)(i, id1);
            ei[i] = (*basisMat)(i, id2);
        }
        lhoper->MultMe(ej, Mej);
        inner_prod = InnerProduct(comm, ei, Mej);
    }
    else
    {
        MFEM_ABORT("Invalid variable index.");
    }

    return inner_prod;
}

int ROM_Basis::MassGramSchmidt(const int var,
                               std::shared_ptr<CAROM::Matrix>& basisMat,
                               const int firstDroppable)
{
    // Mass-induced modified Gram-Schmidt with double orthogonalization.
    // The columns of basisMat are orthonormalized with respect to the
    // mass induced inner product, so that basisMat^T M basisMat = I.
    // Each rank owns its true-dof rows, so the column updates are
    // rank-local; the global coupling is in MassInnerProduct.
    // Columns from firstDroppable on (absorbed offsets) are dropped if
    // numerically dependent on the preceding ones.
    // The test is relative: the residual's round-off is about eps times
    // the column's norm before orthogonalization (n0), so the ratio
    // n1 / n0 sets the accuracy of the new direction.
    // Earlier columns abort if dependent.
    // The decision uses global inner products, so it is rank-invariant.
    // Returns the number of dropped columns.
    const double dropTol = 1.0e-10;
    const int nrows = basisMat->numRows();
    const int ncols = basisMat->numColumns();
    CAROM::Matrix* B = basisMat.get();

    // Columns 0..kept-1 hold the orthonormalized kept columns.
    int kept = 0;
    for (int work=0; work<ncols; ++work)
    {
        const bool droppable = (work >= firstDroppable);

        // Norm before orthogonalization, for the dependence test.
        double n0 = 0.0;
        if (droppable)
            n0 = sqrt(std::max(MassInnerProduct(var, B, work, work), 0.0));

        // Orthogonalize the working column twice for numerical stability.
        for (int pass=0; pass<2; ++pass)
        {
            for (int col=0; col<kept; ++col)
            {
                const double factor =
                    MassInnerProduct(var, B, col, work);
                for (int row=0; row<nrows; ++row)
                    (*B)(row, work) -= factor * (*B)(row, col);
            }
        }

        // Normalize the working column, or drop it.
        const double norm2 = MassInnerProduct(var, B, work, work);
        if (droppable)
        {
            const double n1 = sqrt(std::max(norm2, 0.0));
            // This also drops a zero column (n0 = 0).
            const bool drop = (n1 <= dropTol * n0);
            if (rank == 0)
                cout << "Mass Gram-Schmidt var " << var
                     << ": appended column " << work
                     << " norm before " << n0 << ", after " << n1
                     << ", ratio " << ((n0 > 0.0) ? n1 / n0 : 0.0)
                     << (drop ? ", dropped (dependent)" : ", kept")
                     << endl;
            if (drop) continue;
        }
        else
        {
            MFEM_VERIFY(norm2 > 1.0e-15,
                        "Mass Gram-Schmidt: near-zero column, the basis may "
                        "be mass rank deficient.");
        }

        const double inv_norm = 1.0 / sqrt(norm2);
        for (int row=0; row<nrows; ++row)
            (*B)(row, work) *= inv_norm;

        // Compact the kept columns after a drop.
        if (kept != work)
        {
            for (int row=0; row<nrows; ++row)
                (*B)(row, kept) = (*B)(row, work);
        }
        ++kept;
    }

    MFEM_VERIFY(kept > 0, "Mass Gram-Schmidt: all columns dropped.");
    if (kept < ncols)
        basisMat = basisMat->getFirstNColumns(kept);

    return ncols - kept;
}

void ROM_Basis::ReadSolutionBases(ROM_Options const& input,
                                  const int window)
{
    if (!useVX)
        basisV = ReadBasisROM(rank, basename + "/" + ROMBasisName::V + std::to_string(window) + basisIdentifier, tH1size, rdimv);

    basisE = ReadBasisROM(rank, basename + "/" + ROMBasisName::E + std::to_string(window) + basisIdentifier, tL2size, rdime);

    if (useXV)
        basisX = basisV;
    else
        basisX = ReadBasisROM(rank, basename + "/" + ROMBasisName::X + std::to_string(window) + basisIdentifier, tH1size, rdimx);

    if (useVX)
        basisV = basisX;

    if (mergeXV)
    {
        const int max_model_dim = basisX->numColumns() + basisV->numColumns();
        CAROM::Options static_x_options(tH1size, max_model_dim, 1);
        CAROM::BasisGenerator generator_XV(static_x_options, false);

        Vector Bej(basisX->numRows());  // owns its data
        MFEM_VERIFY(Bej.Size() == tH1size, "");

        CAROM::Vector ej(basisX->numColumns(), false);
        CAROM::Vector CBej(Bej.GetData(), basisX->numRows(), true, false);  // data owned by Bej
        ej = 0.0;
        for (int j=0; j<basisX->numColumns(); ++j)
        {
            ej(j) = 1.0;
            basisX->mult(ej, CBej);

            const bool addSample = generator_XV.takeSample(Bej.GetData());
            MFEM_VERIFY(addSample, "Sample not added");

            ej(j) = 0.0;
        }

        ej.setSize(basisV->numColumns());
        ej = 0.0;

        for (int j=0; j<basisV->numColumns(); ++j)
        {
            ej(j) = 1.0;
            basisV->mult(ej, CBej);

            const bool addSample = generator_XV.takeSample(Bej.GetData());
            MFEM_VERIFY(addSample, "Sample not added");

            ej(j) = 0.0;
        }

        BasisGeneratorFinalSummary(&generator_XV, 0, energyFraction_X, rdimx, "", false);
        rdimv = rdimx;

        cout << rank << ": ROM_Basis used energy fraction " << energyFraction_X
             << " and merged X-X0 and V bases with resulting dimension " << rdimx << endl;

        std::shared_ptr<const CAROM::Matrix> basisX_full = generator_XV.getSpatialBasis();

        // Make a deep copy first rdimx columns of basisX_full, which is inefficient.
        basisX = basisX_full->getFirstNColumns(rdimx);
        MFEM_VERIFY(basisX->numRows() == tH1size, "");
        basisV = basisX;
    }

    if (hyperreductionSamplingType == eqp_energy)
    {
        // Append the unit-energy column to Phi_e (condition 2).
        EnrichEnergyBasisWithUnit();

        // Columns appended from these indices on are absorbed offsets,
        // which the Gram-Schmidt below drops if numerically dependent.
        // The unit-energy column is never dropped (condition 2).
        const int firstAbsX = basisX->numColumns();
        const int firstAbsV = basisV->numColumns();
        const int firstAbsE = basisE->numColumns();

        // With window-dependent offsets the online run is offset-free,
        // and each variable's per-window offsets are absorbed as extra
        // basis columns.
        // These are the window's first samples of the single training
        // run (saveLoadOffset) or of every training parameter
        // (interpolateOffset), so the bases do not depend on the online
        // parameter.
        // This lets the offset-free bases represent the full initial
        // fields, and makes the velocity offset vanish structurally
        // (v_os = 0), so conservation holds for nonzero initial velocity.
        if (absorbOffset)
        {
            // The offset absorption assumes separate X and V bases.
            MFEM_VERIFY(!useXV && !useVX && !mergeXV,
                        "Offset absorption assumes separate X and V bases.");

            const int nabs = (offsetType == interpolateOffset) ?
                             input.numOfflineParameters : 1;
            for (int p=0; p<nabs; ++p)
            {
                LoadAbsorptionOffsets(p, window);

                // Absorb the position offset as a new X basis column.
                AppendColumn(basisX, *initX);
                rdimx += 1;

                // Absorb the velocity offset as a new V basis column,
                // unless it is (numerically) zero (e.g. Sedov, zero
                // initial velocity).
                if (initV->norm() >= 1.0e-15)
                {
                    AppendColumn(basisV, *initV);
                    rdimv += 1;
                }

                // Absorb the energy offset as a new E basis column, after
                // the unit-energy column (they are different vectors).
                AppendColumn(basisE, *initE);
                rdime += 1;
            }
        }

        // Orthonormalize the augmented bases: X in the Euclidean inner
        // product (the position basis is not mass weighted), V and E in
        // the mass-induced inner product so that the reduced mass
        // matrices are identity (Mhat_v = Mhat_e = I).
        // This removes the need for any reduced mass-matrix inverse in
        // the online force assembly.
        // Numerically dependent absorbed columns are dropped.
        if (absorbOffset)
            rdimx -= MassGramSchmidt(0, basisX, firstAbsX);
        rdimv -= MassGramSchmidt(1, basisV, firstAbsV);
        rdime -= MassGramSchmidt(2, basisE, firstAbsE);
    }

    if (isEQP(hyperreductionSamplingType)) return;

    if (use_sns) // TODO: only do in online and not hyperreduce
    {
        basisFv.reset(MultBasisROM(rank, basename + "/" + ROMBasisName::V + std::to_string(window) + basisIdentifier, tH1size, 0, rdimfv, lhoper, 1));
        basisFe.reset(MultBasisROM(rank, basename + "/" + ROMBasisName::E + std::to_string(window) + basisIdentifier, tL2size, 0, rdimfe, lhoper, 2));
        basisFv->write(hyperreduce_basename + "/" + ROMBasisName::Fv + std::to_string(window) + basisIdentifier);
        basisFe->write(hyperreduce_basename + "/" + ROMBasisName::Fe + std::to_string(window) + basisIdentifier);
    }
    else
    {
        basisFv = ReadBasisROM(rank, basename + "/" + ROMBasisName::Fv + std::to_string(window) + basisIdentifier, tH1size, rdimfv);
        basisFe = ReadBasisROM(rank, basename + "/" + ROMBasisName::Fe + std::to_string(window) + basisIdentifier, tL2size, rdimfe);
    }
}

void ROM_Basis::ReadTemporalBases(const int window)
{
    MFEM_VERIFY(!useXV && !useVX && !mergeXV, "Case not implemented");

    int tsize = 0;
    tbasisX = ReadTemporalBasisROM(rank, basename + "/" + ROMBasisName::X + std::to_string(window), tsize, rdimx);
    temporalSize = tsize;
    MFEM_VERIFY(temporalSize > 0, "");

    tbasisV = ReadTemporalBasisROM(rank, basename + "/" + ROMBasisName::V + std::to_string(window), tsize, rdimv);
    MFEM_VERIFY(temporalSize == tsize + VTos, "");
    tbasisE = ReadTemporalBasisROM(rank, basename + "/" + ROMBasisName::E + std::to_string(window), tsize, rdime);
    MFEM_VERIFY(temporalSize == tsize, "");

    // TODO: SNS
    tbasisFv = ReadTemporalBasisROM(rank, basename + "/" + ROMBasisName::Fv + std::to_string(window), tsize, rdimfv);
    MFEM_VERIFY(temporalSize == tsize, "");

    tbasisFe = ReadTemporalBasisROM(rank, basename + "/" + ROMBasisName::Fe + std::to_string(window), tsize, rdimfe);
    MFEM_VERIFY(temporalSize == tsize + VTos, "");
}

// f is a full vector, not a true vector
void ROM_Basis::ProjectFOMtoROM(Vector const& f, Vector & r, const bool timeDerivative)
{
    MFEM_VERIFY(r.Size() == rdimx + rdimv + rdime, "");
    MFEM_VERIFY(f.Size() == (2*H1size) + L2size, "");

    const bool useOffset = offsetInit && (!timeDerivative);

    for (int i=0; i<H1size; ++i)
        (*gfH1)(i) = f[i];

    gfH1->GetTrueDofs(mfH1);

    for (int i=0; i<tH1size; ++i)
        (*fH1)(i) = useOffset ? mfH1[i] - (*initX)(i) : mfH1[i];

    basisX->transposeMult(*fH1, *rX);

    for (int i=0; i<H1size; ++i)
        (*gfH1)(i) = f[H1size + i];

    gfH1->GetTrueDofs(mfH1);

    for (int i=0; i<tH1size; ++i)
        (*fH1)(i) = (useOffset && Voffset) ? mfH1[i] - (*initV)(i) : mfH1[i];

    if (hyperreductionSamplingType == eqp_energy)
    {
        // Mass-weighted projection onto the mass-orthonormal velocity
        // basis: rV = Phi_v^T M_v (v - v_os), using the offset-subtracted
        // velocity fH1 (v_os = 0 for energy-conserving EQP).
        Vector fV(tH1size);
        for (int i=0; i<tH1size; ++i)
            fV[i] = (*fH1)(i);
        Vector MfV(tH1size);
        lhoper->MultMv(fV, MfV);
        CAROM::Vector MfV_c(MfV.GetData(), tH1size, true, false);
        basisV->transposeMult(MfV_c, *rV);
    }
    else
        basisV->transposeMult(*fH1, *rV);

    for (int i=0; i<L2size; ++i)
        (*gfL2)(i) = f[(2*H1size) + i];

    gfL2->GetTrueDofs(mfL2);

    for (int i=0; i<tL2size; ++i)
        (*fL2)(i) = useOffset ? mfL2[i] - (*initE)(i) : mfL2[i];

    if (hyperreductionSamplingType == eqp_energy)
    {
        // Mass-weighted projection onto the mass-orthonormal energy
        // basis: rE = Phi_e^T M_e (e - e_os), using the offset-subtracted
        // energy fL2.
        Vector fE(tL2size);
        for (int i=0; i<tL2size; ++i)
            fE[i] = (*fL2)(i);
        Vector MfE(tL2size);
        lhoper->MultMe(fE, MfE);
        CAROM::Vector MfE_c(MfE.GetData(), tL2size, true, false);
        basisE->transposeMult(MfE_c, *rE);
    }
    else
        basisE->transposeMult(*fL2, *rE);

    for (int i=0; i<rdimx; ++i)
        r[i] = (*rX)(i);

    for (int i=0; i<rdimv; ++i)
        r[rdimx + i] = (*rV)(i);

    for (int i=0; i<rdime; ++i)
        r[rdimx + rdimv + i] = (*rE)(i);
}

// f is a full vector, not a true vector
void ROM_Basis::PrintProjectionError(Vector const& f, Vector const& r)
{
    Vector fr((2*H1size) + L2size);
    LiftROMtoFOM(r, fr);

    const string names[3] = {"X", "V", "E"};
    for (int k=0; k<3; ++k)
    {
        ParGridFunction *gf = (k == 2) ? gfL2 : gfH1;
        Vector u, ur;

        for (int i=0; i<gf->Size(); ++i)
            (*gf)(i) = f[(k*H1size) + i];
        gf->GetTrueDofs(u);

        for (int i=0; i<gf->Size(); ++i)
            (*gf)(i) = fr[(k*H1size) + i];
        gf->GetTrueDofs(ur);

        ur -= u;
        const double norm = sqrt(InnerProduct(comm, u, u));
        const double diff = sqrt(InnerProduct(comm, ur, ur));

        // The error is absolute for a zero field.
        if (rank == 0)
            cout << "Initial state projection error " << names[k] << ": "
                 << (norm > 0.0 ? diff / norm : diff) << ", FOM norm "
                 << norm << endl;
    }
}

void ROM_Basis::ProjectFOMtoROM_V(Vector const& f, Vector & r, const bool timeDerivative)
{
    MFEM_VERIFY(r.Size() == rdimv, "");
    MFEM_VERIFY(f.Size() == H1size, "");

    const bool useOffset = offsetInit && (!timeDerivative);

    for (int i=0; i<H1size; ++i)
        (*gfH1)(i) = f[i];

    gfH1->GetTrueDofs(mfH1);

    for (int i=0; i<tH1size; ++i)
        (*fH1)(i) = (useOffset && Voffset) ? mfH1[i] - (*initV)(i) : mfH1[i];

    basisV->transposeMult(*fH1, *rV);

    for (int i=0; i<rdimv; ++i)
        r[i] = (*rV)(i);
}

// f is a full vector, not a true vector
void ROM_Basis::LiftROMtoFOM(Vector const& r, Vector & f)
{
    MFEM_VERIFY(r.Size() == rdimx + rdimv + rdime, "");
    MFEM_VERIFY(f.Size() == (2*H1size) + L2size, "");

    for (int i=0; i<rdimx; ++i)
        (*rX)(i) = r[i];

    for (int i=0; i<rdimv; ++i)
        (*rV)(i) = r[rdimx + i];

    for (int i=0; i<rdime; ++i)
        (*rE)(i) = r[rdimx + rdimv + i];

    basisX->mult(*rX, *fH1);

    for (int i=0; i<tH1size; ++i)
        mfH1[i] = offsetInit ? (*initX)(i) + (*fH1)(i) : (*fH1)(i);

    gfH1->SetFromTrueDofs(mfH1);

    for (int i=0; i<H1size; ++i)
        f[i] = (*gfH1)(i);

    basisV->mult(*rV, *fH1);

    for (int i=0; i<tH1size; ++i)
        mfH1[i] = (offsetInit && Voffset) ? (*initV)(i) + (*fH1)(i) : (*fH1)(i);

    gfH1->SetFromTrueDofs(mfH1);

    for (int i=0; i<H1size; ++i)
        f[H1size + i] = (*gfH1)(i);

    basisE->mult(*rE, *fL2);

    for (int i=0; i<tL2size; ++i)
        mfL2[i] = offsetInit ? (*initE)(i) + (*fL2)(i) : (*fL2)(i);

    gfL2->SetFromTrueDofs(mfL2);

    for (int i=0; i<L2size; ++i)
        f[(2*H1size) + i] = (*gfL2)(i);
}

// f is a full vector, not a true vector
void ROM_Basis::LiftROMtoFOM_dVdt(Vector const& r, Vector & f)
{
    MFEM_VERIFY(r.Size() == rdimv, "");
    MFEM_VERIFY(f.Size() == H1size, "");

    for (int i=0; i<rdimv; ++i)
        (*rV)(i) = r[i];

    basisV->mult(*rV, *fH1);

    for (int i=0; i<tH1size; ++i)
        mfH1[i] = (*fH1)(i);

    gfH1->SetFromTrueDofs(mfH1);

    for (int i=0; i<H1size; ++i)
        f[i] = (*gfH1)(i);
}

// f is a full vector, not a true vector
void ROM_Basis::LiftROMtoFOM_dEdt(Vector const& r, Vector & f)
{
    MFEM_VERIFY(r.Size() == rdime, "");
    MFEM_VERIFY(f.Size() == L2size, "");

    for (int i=0; i<rdime; ++i)
        (*rE)(i) = r[i];

    basisE->mult(*rE, *fL2);

    for (int i=0; i<tL2size; ++i)
        mfL2[i] = (*fL2)(i);

    gfL2->SetFromTrueDofs(mfL2);

    for (int i=0; i<L2size; ++i)
        f[i] = (*gfL2)(i);
}

void ROM_Basis::LiftToSampleMesh(const Vector &u, Vector &usp) const
{
    MFEM_VERIFY(u.Size() == SolutionSize(), "");  // rdimx + rdimv + rdime
    MFEM_VERIFY(usp.Size() == SolutionSizeSP(), "");  // (2*size_H1_sp) + size_L2_sp

    if (rank == 0)
    {
        for (int i=0; i<rdimx; ++i)
            (*rX)(i) = u[i];

        for (int i=0; i<rdimv; ++i)
            (*rV)(i) = u[rdimx + i];

        for (int i=0; i<rdime; ++i)
            (*rE)(i) = u[rdimx + rdimv + i];

        BXsp->mult(*rX, *spX);
        BVsp->mult(*rV, *spV);
        BEsp->mult(*rE, *spE);

        for (int i=0; i<size_H1_sp; ++i)
        {
            usp[i] = offsetInit ? (*initXsp)(i) + (*spX)(i) : (*spX)(i);
            usp[size_H1_sp + i] = (offsetInit && Voffset) ? (*initVsp)(i) + (*spV)(i) : (*spV)(i);
        }

        for (int i=0; i<size_L2_sp; ++i)
        {
            //usp[(2*size_H1_sp) + i] = std::max((*spE)(i), 0.0);
            usp[(2*size_H1_sp) + i] = offsetInit ? (*initEsp)(i) + (*spE)(i) : (*spE)(i);
        }
    }
}

void ROM_Basis::LiftToSampleMesh_V(const Vector &u, Vector &usp) const
{
    MFEM_VERIFY(u.Size() == rdimv, "");
    MFEM_VERIFY(usp.Size() == size_H1_sp, "");

    if (rank == 0)
    {
        for (int i=0; i<rdimv; ++i)
            (*rV)(i) = u[i];

        BVsp->mult(*rV, *spV);

        for (int i=0; i<size_H1_sp; ++i)
        {
            usp[i] = (offsetInit && Voffset) ? (*initVsp)(i) + (*spV)(i) : (*spV)(i);
        }
    }
}

void ROM_Basis::SampleMeshAddInitialState(Vector &usp) const
{
    MFEM_VERIFY(usp.Size() == SolutionSizeSP(), "");  // (2*size_H1_sp) + size_L2_sp

    if (rank == 0)
    {
        for (int i=0; i<size_H1_sp; ++i)
        {
            usp[i] += (*initXsp)(i);
            usp[size_H1_sp + i] += (*initVsp)(i);
        }

        for (int i=0; i<size_L2_sp; ++i)
        {
            usp[(2*size_H1_sp) + i] += (*initEsp)(i);
        }
    }
}

void ROM_Basis::RestrictFromSampleMesh(const Vector &usp, Vector &u, const bool timeDerivative,
                                       const bool rhs_without_mass_matrix, const DenseMatrix *invMvROM,
                                       const DenseMatrix *invMeROM) const
{
    MFEM_VERIFY(u.Size() == SolutionSize(), "");  // rdimx + rdimv + rdime
    MFEM_VERIFY(usp.Size() == SolutionSizeSP(), "");  // (2*size_H1_sp) + size_L2_sp

    if (RK2AvgFormulation)
    {
        ProjectFromSampleMesh(usp, u, timeDerivative);
        return;
    }

    const bool useOffset = offsetInit && (!timeDerivative);

    // Select entries out of usp on the sample mesh.
    {
        Vector spH1(size_H1_sp);
        Vector spL2(size_L2_sp);

        /* Currently there are no X samples, but this could be used if there are in the future.
            for (int i=0; i<size_H1_sp; ++i)
                spH1[i] = useOffset ? usp[i] - (*initXsp)(i) : usp[i];

        if (sX) sampleSelector->GetSampledValues("X", spH1, *sX);
        */

        for (int i=0; i<size_H1_sp; ++i)
            spH1[i] = (useOffset && Voffset) ? usp[size_H1_sp + i] - (*initVsp)(i) : usp[size_H1_sp + i];

        sampleSelector->GetSampledValues("V", spH1, *sV);

        for (int i=0; i<size_L2_sp; ++i)
            spL2[i] = useOffset ? usp[(2*size_H1_sp) + i] - (*initEsp)(i) : usp[(2*size_H1_sp) + i];

        sampleSelector->GetSampledValues("E", spL2, *sE);
    }

    // ROM operation on source: map sample mesh evaluation to reduced coefficients with respect to solution bases
    BsinvV->transposeMult(*sV, *rV);
    BsinvE->transposeMult(*sE, *rE);

    if (rhs_without_mass_matrix && timeDerivative)
    {
        Vector rhs(rdimv);
        Vector invMrhs(rdimv);
        for (int i=0; i<rdimv; ++i)
            rhs[i] = (*rV)(i);

        // TODO: multiply BsinvV by invMvROM and store that rather than doing 2 mults, in the case of no Gram-Schmidt (will that version be maintained?).
        invMvROM->Mult(rhs, invMrhs);
        for (int i=0; i<rdimv; ++i)
            u[rdimx + i] = invMrhs[i];
    }
    else
    {
        for (int i=0; i<rdimv; ++i)
            u[rdimx + i] = (*rV)(i);
    }

    if (rhs_without_mass_matrix && timeDerivative)
    {
        Vector rhs(rdime);
        Vector invMrhs(rdime);
        for (int i=0; i<rdime; ++i)
            rhs[i] = (*rE)(i);

        invMeROM->Mult(rhs, invMrhs);
        for (int i=0; i<rdime; ++i)
            u[rdimx + rdimv + i] = invMrhs[i];
    }
    else
    {
        for (int i=0; i<rdime; ++i)
            u[rdimx + rdimv + i] = (*rE)(i);
    }
}

void ROM_Basis::RestrictFromSampleMesh_V(const Vector &usp, Vector &u) const
{
    MFEM_VERIFY(u.Size() == rdimv, "");
    MFEM_VERIFY(usp.Size() == size_H1_sp, "");

    for (int i=0; i<size_H1_sp; ++i)
        (*spV)(i) = usp[i];

    BVsp->transposeMult(*spV, *rV);

    for (int i=0; i<rdimv; ++i)
        u[i] = (*rV)(i);
}

void ROM_Basis::RestrictFromSampleMesh_E(const Vector &usp, Vector &u) const
{
    MFEM_VERIFY(u.Size() == rdime, "");
    MFEM_VERIFY(usp.Size() == size_L2_sp, "");

    for (int i=0; i<size_L2_sp; ++i)
        (*spE)(i) = usp[i];

    BEsp->transposeMult(*spE, *rE);

    for (int i=0; i<rdime; ++i)
        u[i] = (*rE)(i);
}

void ROM_Basis::ProjectFromSampleMesh(const Vector &usp, Vector &u,
                                      const bool timeDerivative) const
{
    MFEM_VERIFY(u.Size() == SolutionSize(), "");
    MFEM_VERIFY(usp.Size() == (2*size_H1_sp) + size_L2_sp, "");

    const bool useOffset = offsetInit && (!timeDerivative);

    int ossp = 0;
    int osrom = 0;

    // X
    for (int i=0; i<size_H1_sp; ++i)
        (*spX)(i) = useOffset ? usp[ossp + i] - (*initXsp)(i) : usp[ossp + i];

    BXsp->transposeMult(*spX, *rX);
    BXXinv->mult(*rX, *rX2);

    for (int i=0; i<rdimx; ++i)
        u[osrom + i] = (*rX2)(i);

    osrom += rdimx;
    ossp += size_H1_sp;

    // V
    for (int i=0; i<size_H1_sp; ++i)
        (*spV)(i) = (useOffset && Voffset) ? usp[ossp + i] - (*initVsp)(i) : usp[ossp + i];

    BVsp->transposeMult(*spV, *rV);
    BVVinv->mult(*rV, *rV2);

    for (int i=0; i<rdimv; ++i)
        u[osrom + i] = (*rV2)(i);

    osrom += rdimv;
    ossp += size_H1_sp;

    // E
    for (int i=0; i<size_L2_sp; ++i)
        (*spE)(i) = useOffset ? usp[ossp + i] - (*initEsp)(i) : usp[ossp + i];

    BEsp->transposeMult(*spE, *rE);
    BEEinv->mult(*rE, *rE2);

    for (int i=0; i<rdime; ++i)
        u[osrom + i] = (*rE2)(i);
}

void MapSampleMeshEQP(const int nqe, std::map<int,int> & elem2smesh,
                      std::vector<int> & p)
{
    for (int i=0; i<p.size(); ++i)
    {
        const int elem = p[i] / nqe;
        const int q = p[i] - (elem * nqe);

        const int sampleElem = elem2smesh[elem];
        p[i] = (sampleElem * nqe) + q;
    }
}

ROM_Operator::ROM_Operator(ROM_Options const& input, ROM_Basis *b,
                           Coefficient& rho_coeff, FunctionCoefficient& mat_coeff,
                           const int order_e, const int source,
                           const bool visc, const bool vort, const double cfl,
                           const bool p_assembly, const double cg_tol, const int cg_max_iter,
                           const double ftz_tol, H1_FECollection *H1fec,
                           FiniteElementCollection *L2fec, std::vector<double> *timesteps)
    : TimeDependentOperator(b->SolutionSize()), operFOM(input.FOMoper), basis(b),
      rank(b->GetRank()), hyperreduce(input.hyperreduce), useGramSchmidt(input.GramSchmidt),
      spaceTimeMethod(input.spaceTimeMethod),
      hyperreductionSamplingType(input.hyperreductionSamplingType),
      H1spaceFOM(input.H1FESpace), L2spaceFOM(input.L2FESpace), window(input.window)
{
    if (hyperreduce && rank == 0)
    {
        // Set up the sample mesh
        const int spsize = basis->SolutionSizeSP();

        fx.SetSize(spsize);
        fy.SetSize(spsize);

        spmesh = b->GetSampleMesh();

        // The following code is copied from laghos.cpp to define a LagrangianHydroOperator on spmesh.

        L2FESpaceSP = new ParFiniteElementSpace(spmesh, L2fec);
        H1FESpaceSP = new ParFiniteElementSpace(spmesh, H1fec, spmesh->Dimension());

        xsp_gf = new ParGridFunction(H1FESpaceSP);
        spmesh->SetNodalGridFunction(xsp_gf);

        Vsize_l2sp = L2FESpaceSP->GetVSize();
        Vsize_h1sp = H1FESpaceSP->GetVSize();

        MFEM_VERIFY(((2*Vsize_h1sp) + Vsize_l2sp) == spsize, "");

        Array<int> ossp(4);
        ossp[0] = 0;
        ossp[1] = ossp[0] + Vsize_h1sp;
        ossp[2] = ossp[1] + Vsize_h1sp;
        ossp[3] = ossp[2] + Vsize_l2sp;
        BlockVector S(ossp);

        // On the sample mesh, we impose no essential DOF's. The reason is that it does not
        // make sense to set boundary conditions on the sample mesh boundary, which may lie
        // in the interior of the domain. Also, the boundary conditions on the domain
        // boundary are enforced due to the fact that BVsp is defined as a submatrix of
        // basisV, which has boundary conditions applied in the full-order discretization.

        //cout << "Sample mesh bdr att max " << spmesh->bdr_attributes.Max() << endl;

        // Boundary conditions: all tests use v.n = 0 on the boundary, and we assume
        // that the boundaries are straight.
        {
            Array<int> ess_bdr(spmesh->bdr_attributes.Max()), tdofs1d;
            for (int d = 0; d < spmesh->Dimension(); d++)
            {
                // Attributes 1/2/3 correspond to fixed-x/y/z boundaries, i.e., we must
                // enforce v_x/y/z = 0 for the velocity components.
                ess_bdr = 0;
                ess_bdr[d] = 1;
                H1FESpaceSP->GetEssentialTrueDofs(ess_bdr, tdofs1d, d);
                ess_tdofs.Append(tdofs1d);
            }
        }

        //basis->ApplyEssentialBCtoInitXsp(ess_tdofs);  // TODO: this should be only for v?

        ParGridFunction rho(L2FESpaceSP);
        L2_FECollection l2_fec(order_e, spmesh->Dimension());
        ParFiniteElementSpace l2_fes(spmesh, &l2_fec);
        ParGridFunction l2_rho(&l2_fes), l2_e(&l2_fes);
        l2_rho.ProjectCoefficient(rho_coeff);
        rho.ProjectGridFunction(l2_rho);

        // Piecewise constant ideal gas coefficient over the Lagrangian mesh. The
        // gamma values are projected on a function that stays constant on the moving
        // mesh.
        mat_fec = new L2_FECollection(0, spmesh->Dimension());
        mat_fes = new ParFiniteElementSpace(spmesh, mat_fec);
        mat_gf = new ParGridFunction(mat_fes);
        mat_gf->ProjectCoefficient(mat_coeff);
        mat_gf_coeff = new GridFunctionCoefficient(mat_gf);

        sns1 = (input.SNS && input.dimV == input.dimFv && input.dimE == input.dimFe); // SNS type I
        noMsolve = (useReducedM || useGramSchmidt || sns1);

        operSP = new hydrodynamics::LagrangianHydroOperator(S.Size(), *H1FESpaceSP, *L2FESpaceSP,
                ess_tdofs, rho, source, cfl, mat_gf_coeff,
                visc, vort, p_assembly, cg_tol, cg_max_iter, ftz_tol,
                H1fec->GetBasisType(), noMsolve, noMsolve,
                isEQP(hyperreductionSamplingType));

        {
            // StepRK4EQP data
            const int rXsize = basis->GetDimX();
            const int rVsize = basis->GetDimV();
            const int rEsize = basis->GetDimE();
            MFEM_VERIFY(rXsize + rVsize + rEsize == basis->SolutionSize(), "");

            const int solSize = basis->SolutionSize();
            rk4_k.SetSize(solSize);
            rk4_y.SetSize(solSize);
            rk4_z.SetSize(solSize);
        }

        if (input.spaceTimeMethod != no_space_time)
        {
            ST_ode_solver = new RK4Solver; // TODO: allow for other types of solvers
            ST_ode_solver->Init(*operSP);

            STbasis = new STROM_Basis(input, b, timesteps);
            Sr.SetSize(STbasis->GetTotalNumSamples());
        }
    }
    else if (!hyperreduce)
    {
        MFEM_VERIFY(input.FOMoper->Height() == input.FOMoper->Width(), "");
        fx.SetSize(input.FOMoper->Height());
        fy.SetSize(input.FOMoper->Height());
    }

    if (useReducedM)
    {
        ComputeReducedMv();
        ComputeReducedMe();
    }

    if (hyperreduce && isEQP(hyperreductionSamplingType))
    {
        std::string path_init = basis->GetTestingParameterBasename()
                                + "/ROMoffset" + input.basisIdentifier;

        if (!basis->AbsorbOffset())
        {
            BXtV0 = new CAROM::Vector(basis->GetDimX(), false);
            BXtV0->read(path_init + "/BXt_initV" +
                        std::to_string(input.window));
        }

        path_init = basis->GetRuleBasename();

        BXtBV = new CAROM::Matrix(basis->GetDimX(), basis->GetDimV(), false);
        BXtBV->read(path_init + "/BXtBV" + std::to_string(window));

        ReadSolutionNNLS(input, path_init + "/nnlsV", eqpI, eqpW);
        ReadSolutionNNLS(input, path_init + "/nnlsE", eqpI_E, eqpW_E);

        std::vector<int> elems;
        ReadElementsNNLS(input, path_init + "/nnlsElems", elems);

        std::map<int,int> elem2smesh;
        for (int i=0; i<elems.size(); ++i)
            elem2smesh[elems[i]] = i;

        const IntegrationRule *ir0 = operSP->GetIntegrationRule();
        const int nqe = ir0->GetNPoints();

        MapSampleMeshEQP(nqe, elem2smesh, eqpI);
        MapSampleMeshEQP(nqe, elem2smesh, eqpI_E);

        W_elems.read(path_init + "/WelemsV" + std::to_string(window));
        W_E_elems.read(path_init +"/WelemsE" + std::to_string(window));

        if (hyperreductionSamplingType == eqp_energy)
        {
            // Reduced unit-energy vector for the energy diagnostic.
            oneEhat = new CAROM::Vector(basis->GetDimE(), false);
            oneEhat->read(path_init + "/oneEhat" + std::to_string(window));

            // Offset internal energy, added to the reduced energy so the
            // diagnostic reports the physical total energy (the reduced
            // romS is the offset-subtracted deviation).
            CAROM::Vector energyOffset(1, false);
            energyOffset.read(path_init + "/energyOffset" +
                              std::to_string(window));
            energyOffsetEQP = energyOffset(0);
        }

        // Set nvdof, nedof
        {
            const int e = eqpI[0] / nqe;  // First element index
            Array<int> dofs;
            H1FESpaceSP->GetElementVDofs(e, dofs);
            nvdof = dofs.Size();

            L2FESpaceSP->GetElementVDofs(e, dofs);
            nedof = dofs.Size();
        }
    }
}

void ROM_Operator::ReadSolutionNNLS(ROM_Options const& input, string basename,
                                    std::vector<int> & indices,
                                    std::vector<double> & weights)
{
    cout << "Reading EQP solution for window " << input.window << endl;

    MFEM_VERIFY(indices.size() == 0 && weights.size() == 0, "");

    const string filename = basename + std::to_string(input.window);

    CAROM::HDFDatabase infile;
    const bool fileOpen = infile.open(filename, "r");
    MFEM_VERIFY(fileOpen, "NNLS solution file does not exist.");

    const int n = infile.getDoubleArraySize("weight");
    MFEM_VERIFY(n > 0, "");

    indices.resize(n);
    weights.resize(n);

    infile.getIntegerArray("index", indices.data(), n);
    infile.getDoubleArray("weight", weights.data(), n);

    infile.close();
}

void ROM_Operator::ReadElementsNNLS(ROM_Options const& input, string basename,
                                    std::vector<int> & elems)
{
    cout << "ROM_Operator reading EQP elements for window " << input.window << endl;

    MFEM_VERIFY(elems.size() == 0, "");

    const string filename = basename + std::to_string(input.window);

    std::ifstream infile(filename);
    MFEM_VERIFY(infile.is_open(), "NNLS elements file does not exist.");
    std::string line;
    while (std::getline(infile, line))
    {
        std::vector<std::string> words;
        split_line(line, words);
        elems.push_back(std::stoi(words[0]));
    }
}

void ROM_Basis::GetBasisVectorV(const bool sp, const int id, Vector &v) const
{
    if (sp)  // Sample mesh version
    {
        MFEM_VERIFY(v.Size() == size_H1_sp, "");

        for (int i=0; i<size_H1_sp; ++i)
            v[i] = (*BVsp)(i,id);
    }
    else  // FOM version
    {
        MFEM_VERIFY(v.Size() == tH1size, "");
        for (int i=0; i<tH1size; ++i)
            v[i] = (*basisV)(i,id);
    }
}

void ROM_Basis::GetBasisVectorE(const bool sp, const int id, Vector &v) const
{
    if (sp)  // Sample mesh version
    {
        MFEM_VERIFY(v.Size() == size_L2_sp, "");

        for (int i=0; i<size_L2_sp; ++i)
            v[i] = (*BEsp)(i,id);
    }
    else  // FOM version
    {
        MFEM_VERIFY(v.Size() == tL2size, "");
        for (int i=0; i<tL2size; ++i)
            v[i] = (*basisE)(i,id);
    }
}

void ROM_Basis::Set_dxdt_Reduced(const Vector &x, Vector &y) const
{
    for (int i=0; i<rdimv; ++i)
        (*rV)(i) = x[rdimx + i];

    BsinvX->mult(*rV, *rX);
    for (int i=0; i<rdimx; ++i)
        y[i] = offsetInit ? (*rX)(i) + (*BX0)(i) : (*rX)(i);
}

void ROM_Basis::HyperreduceRHS_V(Vector &v) const
{
    MFEM_VERIFY(useGramSchmidt, "apply reduced mass matrix inverse");
    MFEM_VERIFY(v.Size() == size_H1_sp, "");

    sampleSelector->GetSampledValues("V", v, *sV);

    BsinvV->transposeMult(*sV, *rV);

    // Lift from rV to v
    // Note that here there is the product BVsp BVsp^T, which cannot be simplified and should not be stored.
    BVsp->mult(*rV, *spV);
    for (int i=0; i<size_H1_sp; ++i)
        v[i] = (*spV)(i);
}

void ROM_Basis::HyperreduceRHS_E(Vector &e) const
{
    MFEM_VERIFY(useGramSchmidt, "apply reduced mass matrix inverse");
    MFEM_VERIFY(e.Size() == size_L2_sp, "");

    sampleSelector->GetSampledValues("E", e, *sE);

    BsinvE->transposeMult(*sE, *rE);

    // Lift from rE to e
    // Note that here there is the product BEsp BEsp^T, which cannot be simplified and should not be stored.
    BEsp->mult(*rE, *spE);
    for (int i=0; i<size_L2_sp; ++i)
        e[i] = (*spE)(i);
}

// t is a time sample, ranging from 0 to temporalSize-1.
void ROM_Basis::ScaleByTemporalBasis(const int t, Vector const& u, Vector &ut)
{
    MFEM_VERIFY(u.Size() == SolutionSize() && ut.Size() == u.Size(), "");
    MFEM_VERIFY(tbasisX->numColumns() == rdimx && basisX->numColumns() == rdimx, "");
    MFEM_VERIFY(tbasisV->numColumns() == rdimv && basisV->numColumns() == rdimv, "");
    MFEM_VERIFY(tbasisE->numColumns() == rdime && basisE->numColumns() == rdime, "");

    MFEM_VERIFY(tbasisX->numRows() == temporalSize, "");  // TODO: remove?
    MFEM_VERIFY(tbasisV->numRows() + VTos == temporalSize, "");  // TODO: remove?
    MFEM_VERIFY(tbasisE->numRows() == temporalSize, "");  // TODO: remove?

    MFEM_VERIFY(0 <= t && t < temporalSize, "");

    for (int i=0; i<rdimx; ++i)
        ut[i] = tbasisX->item(t, i) * u[i];

    int os = rdimx;
    for (int i=0; i<rdimv; ++i)
        ut[os + i] = (t == 0) ? 0.0 : tbasisV->item(t - VTos, i) * u[os + i];  // Assuming v=0 at t=0, which is not sampled.

    os += rdimv;
    for (int i=0; i<rdime; ++i)
        ut[os + i] = tbasisE->item(t, i) * u[os + i];
}

CAROM::Matrix* ROM_Basis::MassWeightedWindowProjection(const int var,
        const CAROM::Matrix& basisPrev)
{
    // Build Phi_new^T M Phi_prev one column at a time.
    // Column j is Phi_new^T (M phi_prev_j), reusing the distributed
    // mass action MultMv/MultMe (matching ProjectFOMtoROM); the
    // transposeMult on the distributed new basis performs the
    // cross-rank reduction.
    CAROM::Matrix* basisCur = (var == 1) ? basisV.get() : basisE.get();
    const int n = (var == 1) ? tH1size : tL2size;
    const int rdimCur = basisCur->numColumns();
    const int rdimPrev = basisPrev.numColumns();

    if (var == 2)
        MFEM_VERIFY(L2size == tL2size, "");

    CAROM::Matrix* Bwin = new CAROM::Matrix(rdimCur, rdimPrev, false);

    Vector phi(n), Mphi(n);
    CAROM::Vector col(rdimCur, false);
    for (int j=0; j<rdimPrev; ++j)
    {
        for (int i=0; i<n; ++i)
            phi[i] = basisPrev(i, j);

        if (var == 1)
            lhoper->MultMv(phi, Mphi);
        else
            lhoper->MultMe(phi, Mphi);

        CAROM::Vector Mphi_c(Mphi.GetData(), n, true, false);
        basisCur->transposeMult(Mphi_c, col);

        for (int i=0; i<rdimCur; ++i)
            (*Bwin)(i, j) = col(i);
    }

    return Bwin;
}

void ROM_Basis::computeWindowProjection(const ROM_Basis& basisPrev, ROM_Options const& input, const int window)
{
    // Position uses the Euclidean-orthonormal basis, so its window
    // transition stays Euclidean.
    BwinX = basisX->transposeMult(*basisPrev.basisX);

    if (hyperreductionSamplingType == eqp_energy)
    {
        // The energy-conserving EQP mass-orthonormalizes the velocity
        // and energy bases, so the window transition must be
        // mass-weighted to match the mass-weighted ProjectFOMtoROM and
        // preserve conservation across windows.
        BwinV.reset(MassWeightedWindowProjection(1, *basisPrev.basisV));
        BwinE.reset(MassWeightedWindowProjection(2, *basisPrev.basisE));
    }
    else
    {
        BwinV = basisV->transposeMult(*basisPrev.basisV);
        BwinE = basisE->transposeMult(*basisPrev.basisE);
    }

    if (offsetInit && (input.offsetType == interpolateOffset || input.offsetType == saveLoadOffset))
    {
        // NOTE: for the energy-conserving EQP these offset-difference
        // terms would also need the mass-weighted projection (Phi^T M d)
        // to stay consistent with the mass-weighted BwinV/BwinE above.
        // CEQP currently uses the useInitialState offset, so this branch
        // is not yet exercised; revisit with general offset handling.
        WriteOffsetDiff(*basisPrev.initX, *basisPrev.initV, *basisPrev.initE,
                        *initX, *initV, *initE,
                        testing_parameter_basename + "/", window);
    }
}

void ROM_Basis::WriteOffsetDiff(CAROM::Vector const& prevX,
                                CAROM::Vector const& prevV,
                                CAROM::Vector const& prevE,
                                CAROM::Vector const& osX,
                                CAROM::Vector const& osV,
                                CAROM::Vector const& osE,
                                std::string const& path,
                                const int window) const
{
    CAROM::Vector dX(tH1size, true);
    CAROM::Vector dE(tL2size, true);

    CAROM::Vector Btd(basisX->numColumns(), false);

    prevX.minus(osX, dX);  // dX = prevX - osX
    basisX->transposeMult(dX, Btd);
    Btd.write(path + "BtInitDiffX" + "_" + to_string(window));

    Btd.setSize(basisV->numColumns());
    prevV.minus(osV, dX);  // dX = prevV - osV
    basisV->transposeMult(dX, Btd);
    Btd.write(path + "BtInitDiffV" + "_" + to_string(window));

    Btd.setSize(basisE->numColumns());
    prevE.minus(osE, dE);  // dE = prevE - osE
    basisE->transposeMult(dE, Btd);
    Btd.write(path + "BtInitDiffE" + "_" + to_string(window));
}

void ROM_Basis::writeSP(ROM_Options const& input, const int window) const
{
    // Save files in subdirectory "hyperreduce_basename"
    // If sample mesh is parameter dependent (Rayleigh-Taylor), it is "testing_parameter_basename"
    // If sample mesh is parameter independent (Sedov Blast), it is usual "basename"

    std::string outfile_string = hyperreduce_basename + "/sample_pmesh_" + to_string(window);
    std::ofstream outfile_spmesh(outfile_string.c_str());
    sample_pmesh->ParPrint(outfile_spmesh);

    writeNum(numSamplesX, hyperreduce_basename + "/" + "numSamplesX" + "_" + to_string(window));
    writeNum(numSamplesV, hyperreduce_basename + "/" + "numSamplesV" + "_" + to_string(window));
    writeNum(numSamplesE, hyperreduce_basename + "/" + "numSamplesE" + "_" + to_string(window));

    smm->WriteVariableSampleMap("X", hyperreduce_basename + "/" + "s2sp_X" + "_" + to_string(window));
    smm->WriteVariableSampleMap("Fv", hyperreduce_basename + "/" + "s2sp_V" + "_" + to_string(window));
    smm->WriteVariableSampleMap("Fe", hyperreduce_basename + "/" + "s2sp_E" + "_" + to_string(window));

    writeNum(size_H1_sp, hyperreduce_basename + "/" + "size_H1_sp" + "_" + to_string(window));
    writeNum(size_L2_sp, hyperreduce_basename + "/" + "size_L2_sp" + "_" + to_string(window));

    if (spaceTimeMethod == gnat_lspg) BsinvX->write(hyperreduce_basename + "/" + "BsinvX" + "_" + to_string(window));

    if (BsinvV) BsinvV->write(hyperreduce_basename + "/" + "BsinvV" + "_" + to_string(window));
    BsinvE->write(hyperreduce_basename + "/" + "BsinvE" + "_" + to_string(window));
    BXsp->write(hyperreduce_basename + "/" + "BXsp" + "_" + to_string(window));
    BVsp->write(hyperreduce_basename + "/" + "BVsp" + "_" + to_string(window));
    BEsp->write(hyperreduce_basename + "/" + "BEsp" + "_" + to_string(window));


    if (!isEQP(hyperreductionSamplingType))
    {
        BFvsp->write(hyperreduce_basename + "/" + "BFvsp" + "_" + to_string(window));
        BFesp->write(hyperreduce_basename + "/" + "BFesp" + "_" + to_string(window));
    }

    spX->write(hyperreduce_basename + "/" + "spX" + "_" + to_string(window));
    spV->write(hyperreduce_basename + "/" + "spV" + "_" + to_string(window));
    spE->write(hyperreduce_basename + "/" + "spE" + "_" + to_string(window));

    if (offsetInit || spaceTime) // TODO: why is this necessary for spaceTime case? See SampleMeshAddInitialState
    {
        initXsp->write(testing_parameter_basename + "/" + "initXsp" + "_" + to_string(window));
        initVsp->write(testing_parameter_basename + "/" + "initVsp" + "_" + to_string(window));
        initEsp->write(testing_parameter_basename + "/" + "initEsp" + "_" + to_string(window));
    }

    if (window > 0) // TODO: do not output multiple times
    {
        BwinX->write(basename + "/" + "BwinX" + "_" + to_string(window));
        BwinV->write(basename + "/" + "BwinV" + "_" + to_string(window));
        BwinE->write(basename + "/" + "BwinE" + "_" + to_string(window));
    }
}

void ROM_Basis::readSP(ROM_Options const& input, const int window)
{
    if (spaceTime)
    {
        // Read timeSamples from file
        std::string filename = basename + "/timeSamples.csv";
        std::ifstream infile(filename);

        MFEM_VERIFY(infile.is_open(), "Time sample file does not exist.");
        std::string line;
        std::vector<std::string> words;
        while (std::getline(infile, line))
        {
            split_line(line, words);
            timeSamples.push_back(std::stoi(words[0]));
        }

        infile.close();
    }

    // Load files in subdirectory "hyperreduce_basename"
    // If sample mesh is parameter dependent (Rayleigh-Taylor), it is "testing_parameter_basename"
    // If sample mesh is parameter independent (Sedov Blast), it is usual "basename"

    std::string infile_string = hyperreduce_basename + "/sample_pmesh_" + to_string(window);
    std::ifstream infile_spmesh(infile_string.c_str());
    sample_pmesh = new ParMesh(comm, infile_spmesh);

    readNum(numSamplesX, hyperreduce_basename + "/" + "numSamplesX" + "_" + to_string(window));
    readNum(numSamplesV, hyperreduce_basename + "/" + "numSamplesV" + "_" + to_string(window));
    readNum(numSamplesE, hyperreduce_basename + "/" + "numSamplesE" + "_" + to_string(window));

    readNum(size_H1_sp, hyperreduce_basename + "/" + "size_H1_sp" + "_" + to_string(window));
    readNum(size_L2_sp, hyperreduce_basename + "/" + "size_L2_sp" + "_" + to_string(window));

    sampleSelector = new CAROM::SampleDOFSelector();
    sampleSelector->ReadMapFromFile("X", hyperreduce_basename + "/" + "s2sp_X" + "_" + to_string(window));
    sampleSelector->ReadMapFromFile("V", hyperreduce_basename + "/" + "s2sp_V" + "_" + to_string(window));
    sampleSelector->ReadMapFromFile("E", hyperreduce_basename + "/" + "s2sp_E" + "_" + to_string(window));

    const int ntsamp = spaceTime ? timeSamples.size() : 1;

    BsinvX.reset(nullptr);
    BsinvV.reset(numSamplesV == 0 ? nullptr : new CAROM::Matrix(ntsamp * numSamplesV, rdimfv, false));
    BsinvE.reset(new CAROM::Matrix(ntsamp * numSamplesE, rdimfe, false));

    BXsp = new CAROM::Matrix(size_H1_sp, rdimx, false);
    BVsp = new CAROM::Matrix(size_H1_sp, rdimv, false);
    BEsp = new CAROM::Matrix(size_L2_sp, rdime, false);

    spX = new CAROM::Vector(size_H1_sp, false);
    spV = new CAROM::Vector(size_H1_sp, false);
    spE = new CAROM::Vector(size_L2_sp, false);

    sX = numSamplesX == 0 ? NULL : new CAROM::Vector(numSamplesX, false);
    sV = numSamplesV == 0 ? NULL : new CAROM::Vector(numSamplesV, false);
    sE = new CAROM::Vector(numSamplesE, false);

    if (spaceTimeMethod == gnat_lspg)
    {
        BsinvX.reset(new CAROM::Matrix(timeSamples.size() * numSamplesV, rdimv, false));
        BsinvX->read(hyperreduce_basename + "/" + "BsinvX" + "_" + to_string(window));
    }

    if (BsinvV)
        BsinvV->read(hyperreduce_basename + "/" + "BsinvV" + "_" + to_string(window));
    BsinvE->read(hyperreduce_basename + "/" + "BsinvE" + "_" + to_string(window));

    BXsp->read(hyperreduce_basename + "/" + "BXsp" + "_" + to_string(window));
    BVsp->read(hyperreduce_basename + "/" + "BVsp" + "_" + to_string(window));
    BEsp->read(hyperreduce_basename + "/" + "BEsp" + "_" + to_string(window));

    if (!isEQP(hyperreductionSamplingType))
    {
        BFvsp = new CAROM::Matrix(size_H1_sp, rdimfv, false);
        BFesp = new CAROM::Matrix(size_L2_sp, rdimfe, false);
        BFvsp->read(hyperreduce_basename + "/" + "BFvsp" + "_" + to_string(window));
        BFesp->read(hyperreduce_basename + "/" + "BFesp" + "_" + to_string(window));
    }

    spX->read(hyperreduce_basename + "/" + "spX" + "_" + to_string(window));
    spV->read(hyperreduce_basename + "/" + "spV" + "_" + to_string(window));
    spE->read(hyperreduce_basename + "/" + "spE" + "_" + to_string(window));

    if (offsetInit || spaceTime) // TODO: why is this necessary for spaceTime case? See SampleMeshAddInitialState
    {
        initXsp = new CAROM::Vector(size_H1_sp, false);
        initVsp = new CAROM::Vector(size_H1_sp, false);
        initEsp = new CAROM::Vector(size_L2_sp, false);

        initXsp->read(testing_parameter_basename + "/" + "initXsp" + "_" + to_string(window));
        initVsp->read(testing_parameter_basename + "/" + "initVsp" + "_" + to_string(window));
        initEsp->read(testing_parameter_basename + "/" + "initEsp" + "_" + to_string(window));
    }
}

void ROM_Basis::writePDweights(const int id, const int window) const
{
    if (id >= 0)
    {
        std::string pd_weight_outPath = testing_parameter_basename + "/pd_weight" + to_string(window);
        std::ofstream outfile_pd_weight(pd_weight_outPath.c_str());
        for (int i=0; i < rdimx; ++i)
        {
            outfile_pd_weight << basisX->item(id,i) << endl;
        }
        if (offsetInit) outfile_pd_weight << initX->item(id) << endl;
        outfile_pd_weight.close();
    }
}

void ROM_Operator::ComputeReducedMv()
{
    const int nv = basis->GetDimV();

    if (hyperreduce && rank == 0)
    {
        invMvROM.SetSize(nv);
        const int size_H1_sp = basis->SolutionSizeH1SP();

        Vector vj_sp(size_H1_sp);
        Vector Mvj_sp(size_H1_sp);
        Vector Mvj(nv);
        for (int j=0; j<nv; ++j)
        {
            basis->GetBasisVectorV(true, j, vj_sp);
            operSP->MultMv(vj_sp, Mvj_sp);
            basis->RestrictFromSampleMesh_V(Mvj_sp, Mvj);

            for (int i=0; i<nv; ++i)
                invMvROM(i,j) = Mvj[i];
        }

        invMvROM.Invert();
    }
    else if (!hyperreduce)
    {
        MFEM_ABORT("TODO");
    }
}

void ROM_Operator::ComputeReducedMe()
{
    const int ne = basis->GetDimE();

    if (hyperreduce && rank == 0)
    {
        invMeROM.SetSize(ne);
        const int size_L2_sp = basis->SolutionSizeL2SP();

        Vector ej_sp(size_L2_sp);
        Vector Mej_sp(size_L2_sp);
        Vector Mej(ne);
        for (int j=0; j<ne; ++j)
        {
            basis->GetBasisVectorE(true, j, ej_sp);
            operSP->MultMe(ej_sp, Mej_sp);
            basis->RestrictFromSampleMesh_E(Mej_sp, Mej);

            for (int i=0; i<ne; ++i)
                invMeROM(i,j) = Mej[i];
        }

        invMeROM.Invert();
    }
    else if (!hyperreduce)
    {
        MFEM_ABORT("TODO");
    }
}

void ROM_Operator::UpdateSampleMeshNodes(Vector const& romSol)
{
    if (!hyperreduce || rank != 0)
        return;

    // Lift romSol to the sample mesh space to get X.
    basis->LiftToSampleMesh(romSol, fx);

    MFEM_VERIFY(xsp_gf->Size() == Vsize_h1sp, "");  // Since the sample mesh is serial (only on rank 0).

    for (int i=0; i<Vsize_h1sp; ++i)
        (*xsp_gf)[i] = fx[i];

    spmesh->NewNodes(*xsp_gf, false);
}

void ROM_Operator::Mult(const Vector &x, Vector &y) const
{
    MFEM_VERIFY(x.Size() == basis->SolutionSize(), "");  // rdimx + rdimv + rdime
    MFEM_VERIFY(x.Size() == y.Size(), "");

    if (hyperreduce)
    {
        if (rank == 0)
        {
            basis->LiftToSampleMesh(x, fx);

            operSP->Mult(fx, fy);
            basis->RestrictFromSampleMesh(fy, y, true, (useReducedM && !useGramSchmidt && !sns1), &invMvROM, &invMeROM);
            basis->Set_dxdt_Reduced(x, y);

            operSP->ResetQuadratureData();
        }

        MPI_Bcast(y.GetData(), y.Size(), MPI_DOUBLE, 0, basis->comm);
    }
    else
    {
        basis->LiftROMtoFOM(x, fx);
        operFOM->Mult(fx, fy);
        basis->ProjectFOMtoROM(fy, y, true);
    }
}

void ROM_Operator::InducedInnerProduct(const int id1, const int id2, const int var, const int dim, double &ip)
{
    ip = 0.0;
    if (hyperreduce)
    {
        Vector xj_sp(dim);
        Vector xi_sp(dim);
        Vector Mxj_sp(dim);

        if (var == 1) // velocity
        {
            basis->GetBasisVectorV(true, id1, xj_sp);
            basis->GetBasisVectorV(true, id2, xi_sp);
            operSP->MultMv(xj_sp, Mxj_sp);
        }
        else if (var == 2) // energy
        {
            basis->GetBasisVectorE(true, id1, xj_sp);
            basis->GetBasisVectorE(true, id2, xi_sp);
            operSP->MultMe(xj_sp, Mxj_sp);
        }
        else
            MFEM_ABORT("Invalid input");

        for (int k=0; k<dim; ++k)
        {
            ip += Mxj_sp[k]*xi_sp[k];
        }
    }
    else if (!hyperreduce)
    {
        MFEM_ABORT("TODO");
    }
}

void ROM_Operator::InducedGramSchmidt(const int var, Vector &S)
{
    if (hyperreduce && rank == 0)
    {
        // Induced Gram Schmidt normalization is equivalent to
        // factorizing the basis into X = QR,
        // where size(Q) = size(X), Q is M-orthonormal,
        // and R is square and upper triangular.
        // Matrix X will be substituted by matrix Q.
        int spdim, rdim, offset;
        CAROM::Matrix *X;
        DenseMatrix *R;
        double factor;

        if (var == 1) // velocity
        {
            spdim = basis->SolutionSizeH1SP();
            rdim = basis->GetDimV();
            offset = basis->GetDimX();
            CoordinateBVsp.SetSize(rdim);
            X = basis->GetBVsp();
            R = &CoordinateBVsp;
        }
        else if (var == 2) // energy
        {
            spdim = basis->SolutionSizeL2SP();
            rdim = basis->GetDimE();
            offset = basis->GetDimX() + basis->GetDimV();
            CoordinateBEsp.SetSize(rdim);
            X = basis->GetBEsp();
            R = &CoordinateBEsp;
        }
        else
        {
            MFEM_ABORT("Invalid variable index");
        }

        InducedInnerProduct(0, 0, var, spdim, factor);
        (*R)(0,0) = sqrt(factor);
        for (int k=0; k<spdim; ++k)
        {
            (*X)(k,0) /= (*R)(0,0); // normalize
        }

        for (int j=1; j<rdim; ++j)
        {
            for (int i=0; i<j; ++i)
            {
                InducedInnerProduct(j, i, var, spdim, factor);
                (*R)(i,j) = factor;
                for (int k=0; k<spdim; ++k)
                {
                    (*X)(k,j) -= (*R)(i,j)*(*X)(k,i); // orthogonalize
                }
            }
            InducedInnerProduct(j, j, var, spdim, factor);
            (*R)(j,j) = sqrt(factor);
            for (int k=0; k<spdim; ++k)
            {
                (*X)(k,j) /= (*R)(j,j); // normalize
            }
        }

        // With solution representation by s = Xc = Qd,
        // the coefficients of s with respect to Q is
        // obtained by d = Rc.
        for (int i=0; i<rdim; ++i)
        {
            S[offset+i] *= (*R)(i,i);
            for (int j=i+1; j<rdim; ++j)
            {
                S[offset+i] += (*R)(i,j)*S[offset+j]; // triangular update
            }
        }
    }
    else if (!hyperreduce)
    {
        MFEM_ABORT("TODO");
    }
}

void ROM_Operator::UndoInducedGramSchmidt(const int var, Vector &S, bool keep_data)
{
    if (hyperreduce && rank == 0)
    {
        // Get back the original matrix X from matrix Q by undoing all the operations
        // in the induced Gram Schmidt normalization process.
        // See ROM_Operator::InducedGramSchmidt
        int spdim, rdim, offset;
        CAROM::Matrix *X;
        DenseMatrix *R;

        if (var == 1) // velocity
        {
            spdim = basis->SolutionSizeH1SP();
            rdim = basis->GetDimV();
            offset = basis->GetDimX();
            X = keep_data ? new CAROM::Matrix(*basis->GetBVsp()) : basis->GetBVsp();
            R = &CoordinateBVsp;
        }
        else if (var == 2) // energy
        {
            spdim = basis->SolutionSizeL2SP();
            rdim = basis->GetDimE();
            offset = basis->GetDimX() + basis->GetDimV();
            X = keep_data ? new CAROM::Matrix(*basis->GetBEsp()) : basis->GetBEsp();
            R = &CoordinateBEsp;
        }
        else
        {
            MFEM_ABORT("Invalid variable index");
        }

        for (int j=rdim-1; j>-1; --j)
        {
            for (int k=0; k<spdim; ++k)
            {
                (*X)(k,j) *= (*R)(j,j);
            }
            for (int i=0; i<j; ++i)
            {
                for (int k=0; k<spdim; ++k)
                {
                    (*X)(k,j) += (*R)(i,j)*(*X)(k,i);
                }
            }
        }

        // With solution representation by s = Xc = Qd,
        // the coefficients of s with respect to X is
        // obtained from c = R\d.
        for (int i=rdim-1; i>-1; --i)
        {
            for (int j = rdim-1; j>i; --j)
            {
                S[offset+i] -= (*R)(i,j)*S[offset+j]; // backward substitution
            }
            S[offset+i] /= (*R)(i,i);
        }

        if (keep_data)
            delete X;
        else
            (*R).Clear();
    }
    else if (!hyperreduce)
    {
        MFEM_ABORT("TODO");
    }
}

void ROM_Operator::ApplyHyperreduction(Vector &S)
{
    if (useGramSchmidt && !sns1)
    {
        InducedGramSchmidt(1, S); // velocity
        InducedGramSchmidt(2, S); // energy
        MPI_Bcast(S.GetData(), S.Size(), MPI_DOUBLE, 0, basis->comm);
    }
    basis->ComputeReducedMatrices(sns1);
}

void ROM_Operator::PostprocessHyperreduction(Vector &S, bool keep_data)
{
    if (useGramSchmidt && !sns1)
    {
        UndoInducedGramSchmidt(1, S, keep_data); // velocity
        UndoInducedGramSchmidt(2, S, keep_data); // energy
        MPI_Bcast(S.GetData(), S.Size(), MPI_DOUBLE, 0, basis->comm);
    }
}

void STROM_Basis::LiftToSampleMesh(const int ti, Vector const& u, Vector &usp) const
{
    // Get the basis at timestep ti by scaling by the corresponding temporal basis entries.
    MFEM_VERIFY(u.Size() == SolutionSizeST(), "");
    MFEM_VERIFY(u.Size() == u_ti.Size(), "");
    b->ScaleByTemporalBasis(ti, u, u_ti);
    b->LiftToSampleMesh(u_ti, usp);

    if (ti == 0)
    {
        // At initial time, replace basis approximation with exact initial state on the sample mesh.
        usp = 0.0;
        b->SampleMeshAddInitialState(usp);
    }
}

void STROM_Basis::ApplySpaceTimeHyperreductionInverses(Vector const& u, Vector &w) const
{
    MFEM_VERIFY(u.Size() == GetTotalNumSamples(), "");
    if (GaussNewton)
    {
#ifdef STXV
        MFEM_VERIFY(w.Size() == b->rdimv + b->rdimfv + b->rdimfe, "");
#else
        MFEM_VERIFY(w.Size() == (spaceTimeMethod == gnat_lspg) ? b->rdimv + b->rdimfv + b->rdimfe : b->rdimx + b->rdimfv + b->rdimfe, "");
#endif
    }
    else
    {
        MFEM_VERIFY(w.Size() == b->SolutionSize(), "");
    }

    MFEM_VERIFY(b->numSamplesX == 0, "");

    int os = 0;

    const int ntsamp = GetNumSampledTimes();
    CAROM::Vector uV(GetNumSamplesV(), false);  // TODO: make this a member variable?
    CAROM::Vector wV(b->rdimv, false);  // TODO: make this a member variable?

    if (spaceTimeMethod == gnat_lspg)
    {
        // The X RHS has hyperreduced term V.

        // BsinvX stores the transpose of the pseudo-inverse.
        CAROM::Vector BuX(b->rdimv, false);  // TODO: make this a member variable?

        // Set uV from u

        for (int ti=0; ti<ntsamp; ++ti)
        {
            const int offset = ti * GetNumSpatialSamples();
            for (int i=0; i<b->numSamplesV; ++i)
                uV.item(ti + (i*ntsamp)) = u[offset + i];

            // Note that the ordering of uV must match that in GetSampledSpaceTimeBasis, since it will be multiplied by BsinvV^T.
        }

        // Multiply uV by BsinvX^T

        b->BsinvX->transposeMult(uV, BuX);
        for (int i=0; i<b->rdimv; ++i)
            w[os + i] = BuX.item(i);

        os += b->rdimv;
    }
    else
    {
        // The X equation is linear and has no hyperreduction, just a linear operator multiplication against the vector of V ROM coefficients.
#ifdef STXV
        os += b->rdimv;
#else
        os += b->rdimx;
#endif
    }

    // The V RHS has hyperreduced term Fv.

    // BsinvV stores the transpose of the pseudo-inverse.
    CAROM::Vector BuV(b->rdimfv, false);  // TODO: make this a member variable?
    //CAROM::Vector wV(b->rdimv, false);  // TODO: make this a member variable?

    // Set uV from u

    for (int ti=0; ti<ntsamp; ++ti)
    {
        const int offset = (ti * GetNumSpatialSamples()) + ((spaceTimeMethod == gnat_lspg) ? b->numSamplesV : 0);
        for (int i=0; i<b->numSamplesV; ++i)
            uV.item(ti + (i*ntsamp)) = u[offset + i];

        // Note that the ordering of uV must match that in GetSampledSpaceTimeBasis, since it will be multiplied by BsinvV^T.
    }

    // Multiply uV by STbasisV^T STbasis_Fv BsinvV^T
    // TODO: store the product STbasisV^T STbasis_Fv BsinvV^T

    b->BsinvV->transposeMult(uV, BuV);
    if (GaussNewton)
    {
        for (int i=0; i<b->rdimfv; ++i)
            w[os + i] = BuV.item(i);

        os += b->rdimfv;
    }
    else
    {
        b->PiVtransPiFv->mult(BuV, wV);

        for (int i=0; i<b->rdimv; ++i)
            w[os + i] = wV.item(i);

        os += b->rdimv;
    }

    // The E RHS has hyperreduced term Fe.

    // BsinvE stores the transpose of the pseudo-inverse.
    CAROM::Vector uE(GetNumSamplesE(), false);  // TODO: make this a member variable?
    CAROM::Vector BuE(b->rdimfe, false);  // TODO: make this a member variable?
    CAROM::Vector wE(b->rdime, false);  // TODO: make this a member variable?

    // Set uE from u

    for (int ti=0; ti<ntsamp; ++ti)
    {
        const int offset = (ti * GetNumSpatialSamples()) + ((spaceTimeMethod == gnat_lspg) ? (2*b->numSamplesV) : b->numSamplesV);
        for (int i=0; i<b->numSamplesE; ++i)
            uE.item(ti + (i*ntsamp)) = u[offset + i];

        // Note that the ordering of uE must match that in GetSampledSpaceTimeBasis, since it will be multiplied by BsinvE^T.
    }

    // Multiply uE by STbasisE^T STbasis_Fe BsinvE^T
    // TODO: store the product STbasisE^T STbasis_Fe BsinvE^T

    b->BsinvE->transposeMult(uE, BuE);

    if (GaussNewton)
    {
        for (int i=0; i<b->rdimfe; ++i)
            w[os + i] = BuE.item(i);

        MFEM_VERIFY(w.Size() == os + b->rdimfe, "");
    }
    else
    {
        b->PiEtransPiFe->mult(BuE, wE);

        for (int i=0; i<b->rdime; ++i)
            w[os + i] = wE.item(i);

        MFEM_VERIFY(w.Size() == os + b->rdime, "");
    }
}

// Select sample indices from xsp and set the corresponding values in x.
// ti is the index of the time sample, ranging from 0 to GetNumSampledTimes()-1.
void STROM_Basis::RestrictFromSampleMesh(const int ti, Vector const& usp, Vector &u) const
{
    MFEM_VERIFY(ti < GetNumSampledTimes(), "");
    MFEM_VERIFY(u.Size() == GetTotalNumSamples(), "");
    MFEM_VERIFY(usp.Size() == b->SolutionSizeSP(), "");  // (2*size_H1_sp) + size_L2_sp

    int offset = ti * GetNumSpatialSamples();

    // Select entries out of usp on the sample mesh.

    // TODO: since the X RHS is linear, there should be no sampling of X! A linear operator (stored as a matrix) should simply be applied to the ROM coefficients, not the samples.

    Vector tmp(b->size_H1_sp);
    CAROM::Vector s(b->numSamplesV, false);

    if (spaceTimeMethod == gnat_lspg || spaceTimeMethod == coll_lspg) // use V samples for X
    {
        for (int i=0; i<b->size_H1_sp; ++i)
            tmp[i] = usp[i];

        b->sampleSelector->GetSampledValues("V", tmp, s);

        for (int i=0; i<b->numSamplesV; ++i)
            u[offset + i] = s(i);

        offset += b->numSamplesV;
    }
    else
    {
        MFEM_VERIFY(b->numSamplesX == 0, "");
        //for (int i=0; i<b->numSamplesX; ++i)
        //u[offset + i] = usp[b->s2sp_X[i]];
        offset += b->numSamplesX;
    }

    for (int i=0; i<b->size_H1_sp; ++i)
        tmp[i] = usp[b->size_H1_sp + i];

    b->sampleSelector->GetSampledValues("V", tmp, s);

    for (int i=0; i<b->numSamplesV; ++i)
        u[offset + i] = s(i);

    offset += b->numSamplesV;

    tmp.SetSize(b->size_L2_sp);
    s.setSize(b->numSamplesE);

    for (int i=0; i<b->size_L2_sp; ++i)
        tmp[i] = usp[(2*b->size_H1_sp) + i];

    b->sampleSelector->GetSampledValues("E", tmp, s);

    for (int i=0; i<b->numSamplesE; ++i)
        u[offset + i] = s(i);
}

// TODO: remove argument rdim?
// TODO: remove argument nt?
void ROM_Basis::SetSpaceTimeInitialGuessComponent(Vector& st, std::string const& name,
        ParFiniteElementSpace *fespace,
        const CAROM::Matrix &basis,
        const CAROM::Matrix &tbasis,
        const int nt,
        const int rdim) const
{
    MFEM_VERIFY(rdim == st.Size(), "");

    Vector b(st.Size());

    const std::string fullname = testing_parameter_basename + "/ST_Sol_" + name
                                 + GetRankString6(rank);
    std::ifstream ifs(fullname.c_str());

    const int tvsize = fespace->GetTrueVSize();
    //Vector s(tvsize);
    MFEM_VERIFY(tvsize == basis.numRows() && nt == tbasis.numRows(), "");
    MFEM_VERIFY(rdim == basis.numColumns() && rdim == tbasis.numColumns(), "");

    // Compute the inner product of the input space-time vector against each
    // space-time basis vector, which for the j-th basis vector is
    // \sum_{t=0}^{nt-1} \sum_{i=0}^{tvsize-1} sol(t,i) basis(i,j) tbasis(t,j)
    // Store the result in the vector b.
    // Also, form the mass matrix for the space-time basis.

    DenseMatrix M(rdim);

    b = 0.0;
    M = 0.0;

    // TODO: this is a full-order computation. Should it be hyperreduced?
    // In any case, the FOM solution will need to be read, since the
    // hyperreduction samples are unknown when the FOM solution is written to
    // file, so there does not seem to be potential savings.

    for (int t=0; t<nt; ++t)
    {
        for (int i=0; i<tvsize; ++i)
        {
            double d;
            ifs >> d;
            for (int j=0; j<rdim; ++j)
            {
                b[j] += d * basis(i, j) * tbasis(t, j);
                //s[i] = d;

                for (int k=j; k<rdim; ++k)  // Upper triangular part only
                    M(j,k) += basis(i, j) * tbasis(t, j) * basis(i, k) * tbasis(t, k);
            }
        }
    }

    ifs.close();

    // Assert that the strictly upper triangular part of the mass matrix is zero
    for (int i=0; i<rdim-1; ++i)
        for (int j=i+1; j<rdim; ++j)
        {
            if (fabs(M(i,j)) >= 1.0e-13)
                mfem::out << "M " << M(i,j) << endl;

            MFEM_VERIFY(fabs(M(i,j)) < 1.0e-13, "");
        }

    // TODO: remove the assertion that the mass matrix is diagonal?

    // TODO: is M = I in general?

    // Solve for st
    for (int i=0; i<rdim; ++i)
        st[i] = b[i] / M(i,i);
}

void ROM_Basis::SetSpaceTimeInitialGuess(ROM_Options const& input)
{
    // TODO: this assumes 1 temporal basis vector for each spatial vector. Generalize to allow for multiple temporal basis vectors per spatial vector.

    //st0.SetSize(SolutionSizeST());
    st0.SetSize(SolutionSize());
    st0 = 0.0; // TODO

    // For now, we simply test the reproductive case by projecting the known FOM solution.
    // With hyperreduction, this projection will not be the exact solution of the ROM system,
    // but it should be close.
    // We use the entire FOM space-time solution read from a file in order to compute this projection.

    Vector st0X, st0V, st0E;
    st0X.MakeRef(st0, 0, rdimx);
    st0V.MakeRef(st0, rdimx, rdimv);
    st0E.MakeRef(st0, rdimx + rdimv, rdime);
    SetSpaceTimeInitialGuessComponent(st0X, "Position", input.H1FESpace, *basisX, *tbasisX, temporalSize, rdimx);
    SetSpaceTimeInitialGuessComponent(st0V, "Velocity", input.H1FESpace, *basisV, *tbasisV, temporalSize - VTos, rdimv);
    SetSpaceTimeInitialGuessComponent(st0E, "Energy", input.L2FESpace, *basisE, *tbasisE, temporalSize, rdime);
}

void ROM_Basis::GetSpaceTimeInitialGuess(Vector& st) const
{
    st = st0;
}

ROM_Basis::~ROM_Basis()
{
    delete rX;
    delete rV;
    delete rE;
    delete rX2;
    delete rV2;
    delete rE2;
    delete spX;
    delete spV;
    delete spE;
    delete sX;
    delete sV;
    delete sE;
    delete BXsp;
    delete BVsp;
    delete BEsp;
    delete BFvsp;
    delete BFesp;
    delete initX;
    delete initV;
    delete initE;
    delete initXsp;
    delete initVsp;
    delete initEsp;
    delete smm;
    delete sampleSelector;
    if (!hyperreduce)
    {
        delete fH1;
        delete fL2;
        delete gfH1;
        delete gfL2;
    }
}

void ROM_Operator::SolveSpaceTime(Vector &S)
{
    Vector x;
    basis->GetSpaceTimeInitialGuess(x);

    MFEM_VERIFY(S.Size() == x.Size(), "");

    if (useGramSchmidt)
    {
        //InducedGramSchmidtInitialize(x); // TODO: this assumes 1 temporal basis vector per spatial basis vector and needs to be generalized.
        ApplyHyperreduction(x); // TODO: this assumes 1 temporal basis vector per spatial basis vector and needs to be generalized.
    }

    Vector c(x.Size());
    Vector r(x.Size());

    const int n = basis->SolutionSize();
    const int m = GaussNewton ? basis->GetDimX() + basis->GetDimFv() + basis->GetDimFe() : n;

    MFEM_VERIFY(n == x.Size(), "");

    DenseMatrix jac(m, n);

    MFEM_VERIFY(rank == 0, "Space-time solver is serial");

    // Newton's method, with zero RHS.
    int it;
    double norm0, norm, norm_goal;
    const double rel_tol = 1.0e-8;
    const double abs_tol = 1.0e-12;
    const int print_level = 0;
    const int max_iter = 12;

    EvalSpaceTimeResidual_RK4(x, r);

    // TODO: in parallel, replace Norml2 with sqrt(InnerProduct(comm,...), see vector.hpp.
    norm0 = norm = r.Norml2();
    norm_goal = std::max(rel_tol*norm, abs_tol);

    mfem::out << "Newton initial norm " << norm << '\n';
    x.Print();

    // x_{i+1} = x_i - [DF(x_i)]^{-1} [F(x_i)-b]
    for (it = 0; true; it++)
    {
        MFEM_VERIFY(IsFinite(norm), "norm = " << norm);
        cout << "Newton iteration " << it << endl;  // TODO: remove
        if (print_level >= 0)
        {
            mfem::out << "Newton iteration " << setw(2) << it
                      << " : ||r|| = " << norm;
            if (it > 0)
            {
                mfem::out << ", ||r||/||r_0|| = " << norm/norm0;
            }
            mfem::out << '\n';
        }

        if (norm <= norm_goal)
            break;

        if (it >= max_iter)
            break;

        EvalSpaceTimeJacobian_RK4(x, jac);

        c = r;  // TODO: eliminate c?
        LinearSolve(jac, c.GetData());

        const double c_scale = 0.25; //ComputeScalingFactor(x, b);
        if (c_scale == 0.0)
            break;

        add(x, -c_scale, c, x);

        x.Print();

        EvalSpaceTimeResidual_RK4(x, r);

        norm = r.Norml2();
    }  // end of Newton iteration

    if (it >= max_iter)
        mfem::out << "ERROR: Newton failed to converge" << endl;

    if (useGramSchmidt)
    {
        //InducedGramSchmidtFinalize(x);
        PostprocessHyperreduction(x);
    }

    // Scale by the temporal basis at the final time.
    basis->ScaleByTemporalBasis(basis->GetTemporalSize() - 1, x, S);
}

void ROM_Operator::SolveSpaceTimeGN(Vector &S)
{
    MFEM_VERIFY(rank == 0, "Space-time solver is serial");
    MFEM_VERIFY(GaussNewton, "");
    Vector x;
    basis->GetSpaceTimeInitialGuess(x);

    MFEM_VERIFY(S.Size() == x.Size(), "");

    if (useGramSchmidt)
    {
        //InducedGramSchmidtInitialize(x); // TODO: this assumes 1 temporal basis vector per spatial basis vector and needs to be generalized.
        ApplyHyperreduction(x); // TODO: this assumes 1 temporal basis vector per spatial basis vector and needs to be generalized.
    }

    const int n = (spaceTimeMethod == coll_lspg) ? STbasis->SolutionSizeST() : basis->SolutionSize();
#ifdef STXV
    const int m = GaussNewton ? basis->GetDimV() + basis->GetDimFv() + basis->GetDimFe() : n;
#else
    // TODO: simplify this
    const int m = (spaceTimeMethod == coll_lspg) ? STbasis->GetTotalNumSamples() :
                  (GaussNewton ? ((spaceTimeMethod == gnat_lspg) ? basis->GetDimV() + basis->GetDimFv() + basis->GetDimFe()
                                  : basis->GetDimX() + basis->GetDimFv() + basis->GetDimFe()) : n);
#endif

    Vector c(n);
    Vector r(m);

    MFEM_VERIFY(n == x.Size(), "");

    DenseMatrix jac(m, n);
    DenseMatrix jacNormal(n, n);

    // Newton's method, with zero RHS.
    int it;
    double norm0, norm, norm_goal;
    const double rel_tol = 1.0e-8;
    const double abs_tol = 1.0e-12;
    const int print_level = 0;
    const int max_iter = 2;

    EvalSpaceTimeResidual_RK4(x, r);

    // TODO: in parallel, replace Norml2 with sqrt(InnerProduct(comm,...), see vector.hpp.
    norm0 = norm = r.Norml2();
    norm_goal = std::max(rel_tol*norm, abs_tol);

    mfem::out << "Gauss-Newton initial norm " << norm << '\n';
    x.Print();

    // x_{i+1} = x_i - [DF(x_i)]^{-1} [F(x_i)-b]
    for (it = 0; true; it++)
    {
        MFEM_VERIFY(IsFinite(norm), "norm = " << norm);
        cout << "Newton iteration " << it << endl;  // TODO: remove
        if (print_level >= 0)
        {
            mfem::out << "Newton iteration " << setw(2) << it
                      << " : ||r|| = " << norm;
            if (it > 0)
            {
                mfem::out << ", ||r||/||r_0|| = " << norm/norm0;
            }
            mfem::out << '\n';
        }

        if (norm <= norm_goal)
            break;

        if (it >= max_iter)
            break;

        EvalSpaceTimeJacobian_RK4(x, jac);

        //c = r;  // TODO: eliminate c?
        jac.MultTranspose(r, c);
        MultAtB(jac, jac, jacNormal);

        LinearSolve(jacNormal, c.GetData());  // TODO: use a more stable least-squares solver?

        const double c_scale = 1.0; //ComputeScalingFactor(x, b);
        //if (c_scale == 0.0)
        //break;

        add(x, -c_scale, c, x);

        x.Print();

        EvalSpaceTimeResidual_RK4(x, r);

        norm = r.Norml2();
    }  // end of Newton iteration

    if (it >= max_iter)
        mfem::out << "ERROR: Newton failed to converge" << endl;

    if (useGramSchmidt)
    {
        //InducedGramSchmidtFinalize(x);
        PostprocessHyperreduction(x);
    }

    // Scale by the temporal basis at the final time.
    basis->ScaleByTemporalBasis(basis->GetTemporalSize() - 1, x, S);
}

void ROM_Operator::EvalSpaceTimeJacobian_RK4(Vector const& S, DenseMatrix &J) const
{
    const int n = (spaceTimeMethod == coll_lspg) ? STbasis->SolutionSizeST() : basis->SolutionSize();
#ifdef STXV
    const int m = GaussNewton ? basis->GetDimV() + basis->GetDimFv() + basis->GetDimFe() : n;
#else
    // TODO: simplify this
    const int m = (spaceTimeMethod == coll_lspg) ? STbasis->GetTotalNumSamples() :
                  (GaussNewton ? ((spaceTimeMethod == gnat_lspg) ? basis->GetDimV() + basis->GetDimFv() + basis->GetDimFe()
                                  : basis->GetDimX() + basis->GetDimFv() + basis->GetDimFe()) : n);
#endif

    MFEM_VERIFY(J.Height() == m && J.Width() == n, "");

    J = 0.0;

    Vector r(m);
    Vector rp(m);
    Vector Sp(n);

    EvalSpaceTimeResidual_RK4(S, r);

    const double eps = 1.0e-8;

    for (int j=0; j<n; ++j)
    {
        Sp = S;
        const double eps_j = std::max(eps, eps * fabs(Sp[j]));
        Sp[j] += eps_j;
        EvalSpaceTimeResidual_RK4(Sp, rp);
        rp -= r;
        rp /= eps_j;

        for (int i=0; i<m; ++i)
            J(i,j) = rp[i];
    }

    /*
    ofstream jfile("stjac.txt");
    J.Print(jfile);
    jfile.close();
    */
}

void ROM_Operator::EvalSpaceTimeResidual_RK4(Vector const& S, Vector &f) const
{
    const int rdimx = basis->GetDimX();
    const int rdimv = basis->GetDimV();
    const int rdimfv = basis->GetDimFv();
    const int rdimfe = basis->GetDimFe();

    if (spaceTimeMethod == coll_lspg)
    {
        MFEM_VERIFY(S.Size() == STbasis->SolutionSizeST() && f.Size() == STbasis->GetTotalNumSamples(), "");
    }
    else
    {
        if (GaussNewton)
        {
#ifdef STXV
            MFEM_VERIFY(S.Size() == STbasis->SolutionSizeST() && f.Size() == rdimfv + rdimfe + rdimv, "");
#else
            if (spaceTimeMethod == gnat_lspg)
            {
                MFEM_VERIFY(S.Size() == STbasis->SolutionSizeST() && f.Size() == rdimfv + rdimfe + rdimv, "");
            }
            else
            {
                MFEM_VERIFY(S.Size() == STbasis->SolutionSizeST() && f.Size() == rdimfv + rdimfe + rdimx, "");
            }
#endif
        }
        else
        {
            MFEM_VERIFY(S.Size() == STbasis->SolutionSizeST() && S.Size() == f.Size(), "");
        }
    }

    MFEM_VERIFY(hyperreduce, "");

    Sr = 0.0;

    // Loop over sampled timesteps
    for (int i=0; i<STbasis->GetNumSampledTimes(); ++i)
    {
        const int ti = STbasis->GetTimeSampleIndex(i);
        double t = STbasis->GetTimeSample(i);  // t_n
        double dt = STbasis->GetTimestep(i);
        const double t0 = t;

        // Note: the time index ti corresponds to a time t_n, and we now compute the RK4 residual
        // w(t_{n+1}) - w(t_n) - dt/6 (k1 + 2k2 + 2k3 + k4)
        STbasis->LiftToSampleMesh(ti, S, fx);  // Set fx = w(t_n)

        {   // Update sample mesh nodes
            // TODO: remove this? Is it redundant?
            MFEM_VERIFY(xsp_gf->Size() == Vsize_h1sp, "");  // Since the sample mesh is serial (only on rank 0).

            for (int j=0; j<Vsize_h1sp; ++j)
                (*xsp_gf)[j] = fx[j];

            spmesh->NewNodes(*xsp_gf, false);
        }

        ST_ode_solver->Step(fx, t, dt);

        MFEM_VERIFY(fabs(t - t0 - dt) < 1.0e-12, "");

        // Now fx = w(t_n) + dt/6 (k1 + 2k2 + 2k3 + k4)

        STbasis->LiftToSampleMesh(ti+1, S, fy);  // Set fy = w(t_{n+1})
        fy -= fx;

        // Now fy is the residual w(t_{n+1}) - w(t_n) - dt/6 (k1 + 2k2 + 2k3 + k4)

        STbasis->RestrictFromSampleMesh(i, fy, Sr);
    }

    if (spaceTimeMethod == coll_lspg)
    {
        f = Sr;
        return;
    }

    STbasis->ApplySpaceTimeHyperreductionInverses(Sr, f);

    if (spaceTimeMethod == gnat_lspg)
        return;

    // Evaluate X equations without sampling
    {
        CAROM::Vector v(basis->GetDimV(), false);
#ifdef STXV
        CAROM::Vector xv(basis->GetDimV(), false);
#else
        CAROM::Vector xv(basis->GetDimX(), false);
#endif
        CAROM::Vector x(basis->GetDimX(), false);

        for (int i=0; i<basis->GetDimX(); ++i)
            x.item(i) = S[i];

        for (int i=0; i<basis->GetDimV(); ++i)
            v.item(i) = S[basis->GetDimX() + i];

        // TODO: since the V basis is larger than the X, would it be more accurate to multiply the X equation by Pi_V^T rather than Pi_X^T?
        // Or should the X and V bases be merged into one XV basis? Maybe the V basis would be sufficient.

        // Note that PiXtransPiV contains the RK4 scaling.

#ifdef STXV
        basis->PiXtransPiV->mult(v, xv);
        for (int i=0; i<basis->GetDimV(); ++i)
            f[i] = -xv.item(i);

        // TODO: store PiXtransPiX - PiXtransPiXlag?

        basis->PiXtransPiX->mult(x, xv);
        for (int i=0; i<basis->GetDimV(); ++i)
            f[i] += xv.item(i);

        basis->PiXtransPiXlag->mult(x, xv);
        for (int i=0; i<basis->GetDimV(); ++i)
            f[i] -= xv.item(i);
#else
        basis->PiXtransPiV->mult(v, xv);
        for (int i=0; i<basis->GetDimX(); ++i)
            f[i] = -xv.item(i);

        // TODO: store PiXtransPiX - PiXtransPiXlag?

        basis->PiXtransPiX->mult(x, xv);
        for (int i=0; i<basis->GetDimX(); ++i)
            f[i] += xv.item(i);

        basis->PiXtransPiXlag->mult(x, xv);
        for (int i=0; i<basis->GetDimX(); ++i)
            f[i] -= xv.item(i);
#endif
    }
}

CAROM::GreedySampler* BuildROMDatabase(ROM_Options& romOptions, double& t_final, const int myid, const std::string outputPath,
                                       bool& rom_offline, bool& rom_online, bool& rom_restore, const bool usingWindows, bool& rom_calc_error_indicator, bool& rom_calc_rel_error_nonlocal, bool& rom_calc_rel_error_local, bool& rom_read_greedy_twparam, const char* greedyParamString, const char* greedyErrorIndicatorType, const char* greedySamplingType)
{
    CAROM::GreedySampler* parameterPointGreedySampler = NULL;
    samplingType sampleType = getSamplingType(greedySamplingType);

    romOptions.greedyErrorIndicatorType = getErrorIndicatorType(greedyErrorIndicatorType);

    ifstream f(outputPath + "/greedy_algorithm_data");
    if (f.good())
    {
        parameterPointGreedySampler = new CAROM::GreedyRandomSampler(
            outputPath + "/greedy_algorithm_data",
            outputPath + "/greedy_algorithm_log.txt");
    }
    else
    {
        bool latin_hypercube = sampleType == latinHypercubeSampling;
        parameterPointGreedySampler = new CAROM::GreedyRandomSampler(
            romOptions.greedyParamSpaceMin, romOptions.greedyParamSpaceMax,
            romOptions.greedyParamSpaceSize, true, romOptions.greedyTol, romOptions.greedyAlpha,
            romOptions.greedyMaxClamp, romOptions.greedySubsetSize, romOptions.greedyConvergenceSubsetSize,
            latin_hypercube, outputPath + "/greedy_algorithm_log.txt");

        if (myid == 0)
        {
            ofstream o(outputPath + "/greedy_algorithm_log.txt", std::ios::app);
            o << "Parameter considered: " << greedyParamString << std::endl;
            o << "Error indicator: " << greedyErrorIndicatorType << std::endl;
            o.close();
        }
    }

    // First check if we need to compute another error indicator
    struct CAROM::GreedyErrorIndicatorPoint pointRequiringErrorIndicator = parameterPointGreedySampler->getNextPointRequiringErrorIndicator();
    CAROM::Vector* errorIndicatorPointData = pointRequiringErrorIndicator.point.get();
    struct CAROM::GreedyErrorIndicatorPoint pointRequiringRelativeError = parameterPointGreedySampler->getNextPointRequiringRelativeError();
    CAROM::Vector* samplePointData = pointRequiringRelativeError.point.get();
    double* greedyParam = getGreedyParam(romOptions, greedyParamString);

    if (errorIndicatorPointData != NULL)
    {
        CAROM::Vector* localROM = pointRequiringErrorIndicator.localROM.get();
        std::string localROMString = "";
        for (int i = 0; i < localROM->dim(); i++)
        {
            localROMString += "_" + to_string(localROM->item(i));
        }
        romOptions.basisIdentifier = localROMString;
        *greedyParam = errorIndicatorPointData->item(0);

        double errorIndicatorEnergyFraction = 0.9999;

        std::string fullname = outputPath + "/" +
                               std::string("errorIndicatorVec") + GetRankString6(0);

        if (romOptions.greedyErrorIndicatorType == varyBasisSize)
        {
            if (romOptions.greedytf == -1.0)
            {
                t_final = 0.001;
            }
            else
            {
                t_final = romOptions.greedytf;
            }
        }
        else if (romOptions.greedyErrorIndicatorType == fom)
        {
            if (romOptions.greedytf == -1.0)
            {
                t_final = 0.02;
            }
            else
            {
                t_final = romOptions.greedytf;
            }
        }

        std::ifstream checkfile(fullname);
        if (!checkfile.good())
        {
            if (romOptions.greedyErrorIndicatorType == varyBasisSize)
            {
                rom_read_greedy_twparam = true;
                errorIndicatorEnergyFraction = 0.99;
            }
            if (romOptions.greedyErrorIndicatorType == fom)
            {
                romOptions.basisIdentifier = "_error_indicator";
                rom_offline = true;
                romOptions.hyperreduce = false;
            }
        }

        // Get the rdim for the basis used.
        if (!rom_offline && !usingWindows)
        {
            readNum(romOptions.dimX, outputPath + "/" + "rdimX" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            readNum(romOptions.dimV, outputPath + "/" + "rdimV" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            readNum(romOptions.dimE, outputPath + "/" + "rdimE" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            if (!romOptions.SNS)
            {
                readNum(romOptions.dimFv, outputPath + "/" + "rdimFv" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
                readNum(romOptions.dimFe, outputPath + "/" + "rdimFe" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            }
        }

        if (!(rom_offline && romOptions.greedyErrorIndicatorType == fom))
        {
            ReadGreedyPhase(rom_offline, rom_online, rom_restore, rom_calc_rel_error_nonlocal, rom_calc_rel_error_local,
                            romOptions, outputPath + "/greedy_algorithm_stage.txt");
        }

        rom_calc_error_indicator = true;
        rom_calc_rel_error_nonlocal = false;
        rom_calc_rel_error_local = false;
    }
    else if (samplePointData != NULL)
    {
        rom_calc_rel_error_nonlocal = true;
        rom_calc_rel_error_local = true;
        ReadGreedyPhase(rom_offline, rom_online, rom_restore, rom_calc_rel_error_nonlocal, rom_calc_rel_error_local,
                        romOptions, outputPath + "/greedy_algorithm_stage.txt");

        CAROM::Vector* localROM = pointRequiringRelativeError.localROM.get();
        std::string localROMString = "";
        if (rom_calc_rel_error_local)
        {
            for (int i = 0; i < localROM->dim(); i++)
            {
                localROMString += "_" + to_string(samplePointData->item(i));
            }
        }
        else
        {
            for (int i = 0; i < localROM->dim(); i++)
            {
                localROMString += "_" + to_string(localROM->item(i));
            }
        }

        romOptions.basisIdentifier = localROMString;
        *greedyParam = samplePointData->item(0);

        double errorIndicatorEnergyFraction = 0.9999;

        // Get the rdim for the basis used.
        if (!usingWindows)
        {
            readNum(romOptions.dimX, outputPath + "/" + "rdimX" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            readNum(romOptions.dimV, outputPath + "/" + "rdimV" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            readNum(romOptions.dimE, outputPath + "/" + "rdimE" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            if (!romOptions.SNS)
            {
                readNum(romOptions.dimFv, outputPath + "/" + "rdimFv" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
                readNum(romOptions.dimFe, outputPath + "/" + "rdimFe" + romOptions.basisIdentifier + "_" + to_string(errorIndicatorEnergyFraction));
            }
        }
    }
    else
    {
        // Next check if we need to run FOM for another parameter point
        std::shared_ptr<CAROM::Vector> nextSampleParameterPoint = parameterPointGreedySampler->getNextParameterPoint();
        samplePointData = nextSampleParameterPoint.get();
        if (samplePointData != NULL)
        {
            std::string samplePointDataString = "";
            for (int i = 0; i < samplePointData->dim(); i++)
            {
                samplePointDataString += "_" + to_string(samplePointData->item(i));
            }
            romOptions.basisIdentifier = samplePointDataString;
            *greedyParam = samplePointData->item(0);

            rom_offline = true;
            romOptions.hyperreduce = false;
        }
        else
        {
            // The greedy algorithm procedure has ended
            MFEM_ABORT("The greedy algorithm procedure has ended!");
        }
    }

    return parameterPointGreedySampler;
}

CAROM::GreedySampler* UseROMDatabase(ROM_Options& romOptions, const int myid, const std::string outputPath, const char* greedyParamString)
{

    CAROM::GreedySampler* parameterPointGreedySampler = NULL;

    ifstream f(outputPath + "/greedy_algorithm_data");
    MFEM_VERIFY(f.good(), "The greedy algorithm has not been run yet.")

    parameterPointGreedySampler = new CAROM::GreedyRandomSampler(
        outputPath + "/greedy_algorithm_data");
    double* greedyParam = getGreedyParam(romOptions,greedyParamString);

    CAROM::Vector parameter_point(1, false);
    parameter_point.item(0) = *greedyParam;

    std::shared_ptr<CAROM::Vector> nearestROM = parameterPointGreedySampler->getNearestROM(parameter_point);
    CAROM::Vector* pointData = nearestROM.get();

    MFEM_VERIFY(pointData != NULL, "No parameter points were found");
    std::string pointDataString = "";
    for (int i = 0; i < pointData->dim(); i++)
    {
        pointDataString += "_" + to_string(pointData->item(i));
    }
    romOptions.basisIdentifier = pointDataString;

    return parameterPointGreedySampler;
}

void ROM_Operator::StepRK2Avg(Vector &S, double &t, double &dt) const
{
    MFEM_VERIFY(S.Size() == basis->SolutionSize(), "");  // rdimx + rdimv + rdime

    hydrodynamics::LagrangianHydroOperator *hydro_oper = hyperreduce ? operSP : operFOM;
    if (isEQP(hyperreductionSamplingType) && rank == 0)
    {
        StepRK2AvgEQP(S, t, dt);
    }
    else if (!hyperreduce || rank == 0)
    {
        if (hyperreduce)
            basis->LiftToSampleMesh(S, fx);
        else
            basis->LiftROMtoFOM(S, fx);

        if (hyperreduce && isEQP(hyperreductionSamplingType))
        {
            operSP->SetRomOperator(this);
        }

        const bool sample_mesh_proj = hyperreduce && !isEQP(hyperreductionSamplingType);
        const bool eqp_proj = hyperreduce && isEQP(hyperreductionSamplingType);

        const int Vsize = hyperreduce ? basis->SolutionSizeH1SP() : basis->SolutionSizeH1FOM();
        const int Esize = hyperreduce ? basis->SolutionSizeL2SP() : basis->SolutionSizeL2FOM();
        Vector V(Vsize), dS_dt(fx.Size()), S0(fx);

        CAROM::Vector spV(Vsize, false);
        CAROM::Vector spE(Esize, false);

        // The monolithic BlockVector stores the unknown fields as follows:
        // (Position, Velocity, Specific Internal Energy).
        Vector dv_dt, v0, dx_dt, de_dt;
        v0.SetDataAndSize(S0.GetData() + Vsize, Vsize);
        de_dt.SetDataAndSize(dS_dt.GetData() + (2*Vsize), Esize);
        dv_dt.SetDataAndSize(dS_dt.GetData() + Vsize, Vsize);
        dx_dt.SetDataAndSize(dS_dt.GetData(), Vsize);

        const int rXsize = basis->GetDimX();
        const int rVsize = basis->GetDimV();
        const int rEsize = basis->GetDimE();
        MFEM_VERIFY(rXsize + rVsize + rEsize == basis->SolutionSize(), "");

        Vector rS0(S);
        Vector rV(rVsize), rdS_dt(S.Size());
        Vector rdv_dt, rv0, rdx_dt, rde_dt;
        rv0.SetDataAndSize(rS0.GetData() + rXsize, rVsize);
        rde_dt.SetDataAndSize(rdS_dt.GetData() + rXsize + rVsize, rEsize);
        rdv_dt.SetDataAndSize(rdS_dt.GetData() + rXsize, rVsize);
        rdx_dt.SetDataAndSize(rdS_dt.GetData(), rXsize);

        rdS_dt = 0.0;

        // In each sub-step:
        // - Update the global state Vector S.
        // - Compute dv_dt using S.
        // - Update V using dv_dt.
        // - Compute de_dt and dx_dt using S and V.

        // -- 1.
        // S is S0.
        hydro_oper->UpdateMesh(fx);
        hydro_oper->SolveVelocity(fx, dS_dt);
        if (sample_mesh_proj) basis->HyperreduceRHS_V(dv_dt); // Set dv_dt based on RHS computed by SolveVelocity
        else if (eqp_proj)
        {
            CAROM::Vector dv_dt_libROM(dv_dt.GetData(), dv_dt.Size(), false, false);

            rdv_dt = eqpFv;
            // Lift eqpFv to sample mesh space.

            CAROM::Vector eqpFv_libROM(eqpFv.GetData(), eqpFv.Size(), false, false);
            basis->GetBVsp()->mult(eqpFv_libROM, spV);  // multPlus could be useful
            dv_dt_libROM += spV;
        }

        // V = v0 + 0.5 * dt * dv_dt;
        add(v0, 0.5 * dt, dv_dt, V);
        if (eqp_proj) add(rv0, 0.5 * dt, rdv_dt, rV);
        hydro_oper->SolveEnergy(fx, V, dS_dt);
        if (sample_mesh_proj) basis->HyperreduceRHS_E(de_dt); // Set de_dt based on RHS computed by SolveEnergy
        dx_dt = V;

        if (eqp_proj)
        {
            CAROM::Vector de_dt_libROM(de_dt.GetData(), de_dt.Size(), false, false);

            rde_dt = eqpFe;
            // Lift eqpFe to sample mesh space.

            CAROM::Vector eqpFe_libROM(eqpFe.GetData(), eqpFe.Size(), false, false);
            basis->GetBEsp()->mult(eqpFe_libROM, spE);  // multPlus could be useful
            de_dt_libROM += spE;
        }

        if (eqp_proj)
        {
            rdx_dt = rV;
        }

        // -- 2.
        // S = S0 + 0.5 * dt * dS_dt;
        add(S0, 0.5 * dt, dS_dt, fx);
        if (eqp_proj) add(rS0, 0.5 * dt, rdS_dt, S);
        hydro_oper->ResetQuadratureData();
        hydro_oper->UpdateMesh(fx);
        hydro_oper->SolveVelocity(fx, dS_dt);
        if (sample_mesh_proj) basis->HyperreduceRHS_V(dv_dt); // Set dv_dt based on RHS computed by SolveVelocity

        if (eqp_proj)
        {
            CAROM::Vector dv_dt_libROM(dv_dt.GetData(), dv_dt.Size(), false, false);

            rdv_dt = eqpFv;
            // Lift eqpFv to sample mesh space.

            CAROM::Vector eqpFv_libROM(eqpFv.GetData(), eqpFv.Size(), false, false);
            basis->GetBVsp()->mult(eqpFv_libROM, spV);  // multPlus could be useful
            dv_dt_libROM += spV;
        }

        // V = v0 + 0.5 * dt * dv_dt;
        add(v0, 0.5 * dt, dv_dt, V);
        if (eqp_proj) add(rv0, 0.5 * dt, rdv_dt, rV);
        hydro_oper->SolveEnergy(fx, V, dS_dt);
        if (sample_mesh_proj) basis->HyperreduceRHS_E(de_dt); // Set de_dt based on RHS computed by SolveEnergy
        dx_dt = V;

        if (eqp_proj)
        {
            CAROM::Vector de_dt_libROM(de_dt.GetData(), de_dt.Size(), false, false);

            rde_dt = eqpFe;
            // Lift eqpFe to sample mesh space.

            CAROM::Vector eqpFe_libROM(eqpFe.GetData(), eqpFe.Size(), false, false);
            basis->GetBEsp()->mult(eqpFe_libROM, spE);  // multPlus could be useful
            de_dt_libROM += spE;
        }

        if (eqp_proj)
        {
            rdx_dt = rV;
        }

        // -- 3.
        // S = S0 + dt * dS_dt.
        add(S0, dt, dS_dt, fx);
        if (eqp_proj) add(rS0, dt, rdS_dt, S);
        hydro_oper->ResetQuadratureData();

        MFEM_VERIFY(!useReducedM, "");

        if (!isEQP(hyperreductionSamplingType))
        {
            if (hyperreduce)
                basis->RestrictFromSampleMesh(fx, S, false);
            else
                basis->ProjectFOMtoROM(fx, S);
        }
    }

    if (hyperreduce)
    {
        MPI_Bcast(S.GetData(), S.Size(), MPI_DOUBLE, 0, basis->comm);
    }

    t += dt;
}

void ROM_Operator::StepRK4EQP(Vector &S, double &t, double &dt) const
{
    MFEM_ASSERT(rank == 0 && isEQP(hyperreductionSamplingType) && hyperreduce,
                "StepRK4EQP needs more general support");

    MFEM_ASSERT(S.Size() == basis->SolutionSize(), "");  // rdimx + rdimv + rdime

    hydrodynamics::LagrangianHydroOperator *hydro_oper = hyperreduce ? operSP : operFOM;

    if (hyperreduce && isEQP(hyperreductionSamplingType))
        hydro_oper->SetRomOperator(this);

    EQPmult(t, hydro_oper, S, rk4_k); // k1

    add(S, dt/2.0, rk4_k, rk4_y);
    add(S, dt/6.0, rk4_k, rk4_z);

    EQPmult(t + dt/2.0, hydro_oper, rk4_y, rk4_k); // k2
    add(S, dt/2.0, rk4_k, rk4_y);
    rk4_z.Add(dt/3.0, rk4_k);

    EQPmult(t + dt/2.0, hydro_oper, rk4_y, rk4_k); // k3
    add(S, dt, rk4_k, rk4_y);
    rk4_z.Add(dt/3.0, rk4_k);

    EQPmult(t + dt, hydro_oper, rk4_y, rk4_k); // k4
    add(rk4_z, dt/6.0, rk4_k, S);
    t += dt;
}
