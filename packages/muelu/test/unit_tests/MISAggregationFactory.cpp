// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#include <string>
#include <vector>

#include <Teuchos_FancyOStream.hpp>
#include <Teuchos_ScalarTraits.hpp>
#include <Teuchos_UnitTestHarness.hpp>
#include <Teuchos_VerboseObject.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <Xpetra_ImportFactory.hpp>
#include <Xpetra_VectorFactory.hpp>

#include <MueLu_AmalgamationFactory.hpp>
#include <MueLu_CoalesceDropFactory.hpp>
#include <MueLu_CoarseMapFactory.hpp>
#include <MueLu_config.hpp>
#include <MueLu_TestHelpers.hpp>
#include <MueLu_Version.hpp>
#include <MueLu_Aggregates.hpp>
#include <MueLu_LWGraph.hpp>
#include <MueLu_MISAggregationCommHelper.hpp>
#include <MueLu_MISAggregationFactory.hpp>
#include <MueLu_MISAggregationPhase1Algorithm.hpp>
#include <MueLu_ParameterListInterpreter.hpp>
#include <MueLu_TentativePFactory.hpp>
#include <MueLu_Hierarchy.hpp>

namespace MueLuTests {

namespace MISTest {

// Build the graph of A with the standard amalgamation and dropping factories.
template <class Scalar, class LocalOrdinal, class GlobalOrdinal, class Node>
Teuchos::RCP<MueLu::LWGraph<LocalOrdinal, GlobalOrdinal, Node>> BuildGraph(const Teuchos::RCP<Xpetra::Matrix<Scalar, LocalOrdinal, GlobalOrdinal, Node>>& A) {
#include <MueLu_UseShortNames.hpp>
  Level level;
  TestHelpers::TestFactory<SC, LO, GO, NO>::createSingleLevelHierarchy(level);
  level.Set("A", A);

  RCP<AmalgamationFactory> amalgFact = rcp(new AmalgamationFactory());
  RCP<CoalesceDropFactory> dropFact  = rcp(new CoalesceDropFactory());
  dropFact->SetFactory("UnAmalgamationInfo", amalgFact);
  level.Request("Graph", dropFact.get());
  dropFact->Build(level);
  return level.Get<RCP<LWGraph>>("Graph", dropFact.get());
}

// Build MIS aggregates with the factory.
template <class Scalar, class LocalOrdinal, class GlobalOrdinal, class Node>
Teuchos::RCP<MueLu::Aggregates<LocalOrdinal, GlobalOrdinal, Node>> BuildAggregates(const Teuchos::RCP<Xpetra::Matrix<Scalar, LocalOrdinal, GlobalOrdinal, Node>>& A,
                                                                                   const Teuchos::ParameterList& params) {
#include <MueLu_UseShortNames.hpp>
  Level level;
  TestHelpers::TestFactory<SC, LO, GO, NO>::createSingleLevelHierarchy(level);
  level.Set("A", A);

  RCP<AmalgamationFactory> amalgFact = rcp(new AmalgamationFactory());
  RCP<CoalesceDropFactory> dropFact  = rcp(new CoalesceDropFactory());
  dropFact->SetFactory("UnAmalgamationInfo", amalgFact);

  RCP<MISAggregationFactory> aggFact = rcp(new MISAggregationFactory());
  aggFact->SetParameterList(params);
  aggFact->SetFactory("Graph", dropFact);
  aggFact->SetFactory("DofsPerNode", dropFact);

  level.Request("Aggregates", aggFact.get());
  aggFact->Build(level);
  return level.Get<RCP<Aggregates>>("Aggregates", aggFact.get());
}

// Check invariants of a (possibly coupled) aggregation:
//  - every non-Dirichlet node is aggregated, Dirichlet nodes are not
//  - ghost entries agree with the owner
//  - every local aggregate is non-empty and contains its root
template <class LO, class GO, class NO>
void CheckAggregates(const MueLu::LWGraph<LO, GO, NO>& graph, const MueLu::Aggregates<LO, GO, NO>& aggregates,
                     Teuchos::FancyOStream& out, bool& success) {
  using LOVector                     = Xpetra::Vector<LO, LO, GO, NO>;
  const LO numRows                   = graph.GetNodeNumVertices();
  const LO numCols                   = graph.GetImportMap()->getLocalNumElements();
  const int myRank                   = graph.GetComm()->getRank();
  const LO numAggs                   = aggregates.GetNumAggregates();
  Teuchos::ArrayRCP<const LO> v2a    = aggregates.GetVertex2AggId()->getData(0);
  Teuchos::ArrayRCP<const LO> winner = aggregates.GetProcWinner()->getData(0);
  auto boundary                      = graph.GetBoundaryNodeMap();

  int numErrors = 0;
  for (LO i = 0; i < numRows; i++) {
    if (boundary(i)) {
      if (winner[i] != MUELU_UNASSIGNED) numErrors++;
    } else if (winner[i] == MUELU_UNASSIGNED || v2a[i] < 0) {
      numErrors++;
    }
  }

  // ghosts must agree with owners
  auto importer             = Xpetra::ImportFactory<LO, GO, NO>::Build(graph.GetDomainMap(), graph.GetImportMap());
  RCP<LOVector> ownedAgg    = Xpetra::VectorFactory<LO, LO, GO, NO>::Build(graph.GetDomainMap());
  RCP<LOVector> ownedWinner = Xpetra::VectorFactory<LO, LO, GO, NO>::Build(graph.GetDomainMap());
  {
    auto a = ownedAgg->getDataNonConst(0);
    auto w = ownedWinner->getDataNonConst(0);
    for (LO i = 0; i < numRows; i++) {
      a[i] = v2a[i];
      w[i] = winner[i];
    }
  }
  RCP<LOVector> ghostAgg    = Xpetra::VectorFactory<LO, LO, GO, NO>::Build(graph.GetImportMap());
  RCP<LOVector> ghostWinner = Xpetra::VectorFactory<LO, LO, GO, NO>::Build(graph.GetImportMap());
  ghostAgg->doImport(*ownedAgg, *importer, Xpetra::INSERT);
  ghostWinner->doImport(*ownedWinner, *importer, Xpetra::INSERT);
  {
    auto a = ghostAgg->getData(0);
    auto w = ghostWinner->getData(0);
    for (LO i = numRows; i < numCols; i++) {
      if (w[i] != winner[i]) numErrors++;
      if (w[i] != MUELU_UNASSIGNED && a[i] != v2a[i]) numErrors++;
    }
  }

  // aggregates are non-empty and their ids are valid
  std::vector<LO> sizes(numAggs, 0);
  for (LO i = 0; i < numCols; i++)
    if (winner[i] == myRank) {
      if (v2a[i] < 0 || v2a[i] >= numAggs)
        numErrors++;
      else
        sizes[v2a[i]]++;
    }
  for (LO a = 0; a < numAggs; a++)
    if (sizes[a] == 0) numErrors++;
  for (LO i = 0; i < numRows; i++)
    if (aggregates.IsRoot(i) && winner[i] != myRank) numErrors++;

  int globalErrors = 0;
  Teuchos::reduceAll(*graph.GetComm(), Teuchos::REDUCE_SUM, numErrors, Teuchos::outArg(globalErrors));
  TEST_EQUALITY(globalErrors, 0);
}

}  // namespace MISTest

TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Constructor, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  out << "version: " << MueLu::Version() << std::endl;
  RCP<MISAggregationFactory> aggFact = rcp(new MISAggregationFactory());
  TEST_EQUALITY(aggFact != Teuchos::null, true);

  auto validParamList = aggFact->GetValidParameterList();
  TEST_EQUALITY(validParamList != Teuchos::null, true);
  TEST_EQUALITY(validParamList->isParameter("aggregation: mis remote leftovers"), true);
  TEST_EQUALITY(validParamList->template get<bool>("aggregation: mis remote leftovers"), true);
  TEST_EQUALITY(validParamList->isParameter("aggregation: mis rank priority"), true);
  TEST_EQUALITY(validParamList->template get<std::string>("aggregation: mis rank priority"), "ml");

  Teuchos::ParameterList params;
  params.set("aggregation: mis rank priority", "hash");
  TEST_NOTHROW(aggFact->SetParameterList(params));
  params.set("aggregation: mis rank priority", "unknown");
  TEST_THROW(aggFact->SetParameterList(params), Teuchos::Exceptions::InvalidParameterValue);
}  // Constructor

// Check the root set of phase 1 directly: roots are at distance >= 3 and the set is maximal.
TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Phase1RootsAreMIS2, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  using AggStatHostType = typename MueLu::AggregationAlgorithmBase<LO, GO, NO>::AggStatHostType;

  for (std::string rankPriority : {"hash", "ml"}) {
    out << "aggregation: mis rank priority = " << rankPriority << std::endl;
    RCP<Matrix> A      = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DPoisson(23, 17);
    RCP<LWGraph> graph = MISTest::BuildGraph<SC, LO, GO, NO>(A);

    const LO numRows = graph->GetNodeNumVertices();
    const LO numCols = graph->GetImportMap()->getLocalNumElements();

    Aggregates aggregates(*graph);
    AggStatHostType aggStat("aggStat", numRows);
    Kokkos::deep_copy(aggStat, MueLu::READY);
    LO numNonAggregated = numRows;

    Teuchos::ParameterList params;
    params.set("aggregation: mis rank priority", rankPriority);
    RCP<MISAggregationCommHelper> helper = rcp(new MISAggregationCommHelper(*graph));
    MISAggregationPhase1Algorithm phase1(helper);
    phase1.BuildAggregatesNonKokkos(params, *graph, aggregates, aggStat, numNonAggregated);

    // Phase 1 aggregates every node within distance 1 of a root.
    ArrayRCP<LO> isRoot(numCols, 0);
    for (LO i = 0; i < numRows; i++)
      isRoot[i] = aggregates.IsRoot(i);
    helper->UpdateGhosts(isRoot);

    ArrayRCP<const LO> v2a    = aggregates.GetVertex2AggId()->getData(0);
    ArrayRCP<const LO> winner = aggregates.GetProcWinner()->getData(0);

    int numErrors = 0;
    ArrayRCP<LO> rootsInClosedNbhd(numCols, 0);
    for (LO i = 0; i < numRows; i++) {
      LO count       = isRoot[i];
      auto neighbors = graph->getNeighborVertices(i);
      for (int j = 0; j < neighbors.length; j++)
        if (neighbors(j) != i) count += isRoot[neighbors(j)];
      rootsInClosedNbhd[i] = count;
      // independence at distance <= 2: no closed neighborhood contains two roots
      if (count > 1) numErrors++;
      // a node is aggregated iff it is a root or has a root neighbor
      if ((count > 0) != (winner[i] != MUELU_UNASSIGNED)) numErrors++;
      // nodes are in the aggregate of their root
      if (count == 1 && !isRoot[i]) {
        bool found = false;
        for (int j = 0; j < neighbors.length; j++) {
          LO neigh = neighbors(j);
          if (isRoot[neigh] && winner[neigh] == winner[i] && v2a[neigh] == v2a[i]) found = true;
        }
        if (!found) numErrors++;
      }
    }
    helper->UpdateGhosts(rootsInClosedNbhd);

    // maximality: every node has a root within distance 2
    for (LO i = 0; i < numRows; i++) {
      bool near      = rootsInClosedNbhd[i] > 0;
      auto neighbors = graph->getNeighborVertices(i);
      for (int j = 0; j < neighbors.length; j++)
        if (rootsInClosedNbhd[neighbors(j)] > 0) near = true;
      if (!near) numErrors++;
    }

    int globalErrors = 0;
    Teuchos::reduceAll(*graph->GetComm(), Teuchos::REDUCE_SUM, numErrors, Teuchos::outArg(globalErrors));
    TEST_EQUALITY(globalErrors, 0);

    GO numLocalAggregated = numRows - numNonAggregated, numGlobalAggregated = 0;
    Teuchos::reduceAll(*graph->GetComm(), Teuchos::REDUCE_SUM, numLocalAggregated, Teuchos::outArg(numGlobalAggregated));
    TEST_EQUALITY(numGlobalAggregated > 0, true);
  }
}  // Phase1RootsAreMIS2

TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Build1D, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  RCP<Matrix> A      = TestHelpers::TestFactory<SC, LO, GO, NO>::Build1DPoisson(100);
  RCP<LWGraph> graph = MISTest::BuildGraph<SC, LO, GO, NO>(A);

  Teuchos::ParameterList params;
  RCP<Aggregates> aggregates = MISTest::BuildAggregates<SC, LO, GO, NO>(A, params);
  MISTest::CheckAggregates<LO, GO, NO>(*graph, *aggregates, out, success);

  // In 1D, MIS-2 roots are 3 to 5 nodes apart, so there are between 20 and 34 roots. Leftovers may add a few aggregates.
  GO numGlobalAggs = aggregates->GetNumGlobalAggregatesComputeIfNeeded();
  out << "number of aggregates: " << numGlobalAggs << std::endl;
  TEST_EQUALITY(numGlobalAggs >= 20 && numGlobalAggs <= 50, true);
}  // Build1D

TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Build2D, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  RCP<Matrix> A      = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DPoisson(40, 40);
  RCP<LWGraph> graph = MISTest::BuildGraph<SC, LO, GO, NO>(A);
  const int numRanks = A->getRowMap()->getComm()->getSize();

  for (std::string rankPriority : {"hash", "ml"})
    for (bool remoteLeftovers : {true, false}) {
      out << "aggregation: mis rank priority = " << rankPriority << ", aggregation: mis remote leftovers = " << remoteLeftovers << std::endl;
      Teuchos::ParameterList params;
      params.set("aggregation: mis rank priority", rankPriority);
      params.set("aggregation: mis remote leftovers", remoteLeftovers);
      RCP<Aggregates> aggregates = MISTest::BuildAggregates<SC, LO, GO, NO>(A, params);
      MISTest::CheckAggregates<LO, GO, NO>(*graph, *aggregates, out, success);

      // the aggregates of a 2D problem distributed by rows will cross processors
      TEST_EQUALITY(aggregates->AggregatesCrossProcessors(), numRanks > 1);

      GO numGlobalAggs = aggregates->GetNumGlobalAggregatesComputeIfNeeded();
      out << "number of aggregates: " << numGlobalAggs << std::endl;
      // average aggregate size should be in a reasonable range (ideally 3x3)
      TEST_EQUALITY(numGlobalAggs >= 1600 / 13 && numGlobalAggs <= 1600 / 4, true);
    }
}  // Build2D

TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Build2DElasticity, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  // two dofs per node
  RCP<Matrix> A      = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DElasticity(20, 20);
  RCP<LWGraph> graph = MISTest::BuildGraph<SC, LO, GO, NO>(A);
  TEST_EQUALITY(Teuchos::as<GO>(graph->GetDomainMap()->getGlobalNumElements()), 400);

  Teuchos::ParameterList params;
  RCP<Aggregates> aggregates = MISTest::BuildAggregates<SC, LO, GO, NO>(A, params);
  MISTest::CheckAggregates<LO, GO, NO>(*graph, *aggregates, out, success);
}  // Build2DElasticity

// Exercise phases 2c and 3 by turning off phase 2b.
TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, LeftoverPhases, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  RCP<Matrix> A      = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DPoisson(31, 29);
  RCP<LWGraph> graph = MISTest::BuildGraph<SC, LO, GO, NO>(A);
  const LO numRows   = graph->GetNodeNumVertices();
  const int myRank   = graph->GetComm()->getRank();

  for (bool enable2a : {true, false})
    for (bool remoteLeftovers : {true, false}) {
      out << "aggregation: enable phase 2a = " << enable2a << ", aggregation: mis remote leftovers = " << remoteLeftovers << std::endl;
      Teuchos::ParameterList params;
      params.set("aggregation: enable phase 2a", enable2a);
      params.set("aggregation: enable phase 2b", false);
      params.set("aggregation: mis remote leftovers", remoteLeftovers);
      RCP<Aggregates> aggregates = MISTest::BuildAggregates<SC, LO, GO, NO>(A, params);
      MISTest::CheckAggregates<LO, GO, NO>(*graph, *aggregates, out, success);

      // Without phase 2b, leftovers are only put into remote aggregates by phase 2c or phase 3.
      ArrayRCP<const LO> winner = aggregates->GetProcWinner()->getData(0);
      GO localRemote = 0, globalRemote = 0;
      for (LO i = 0; i < numRows; i++)
        if (winner[i] != myRank) localRemote++;
      Teuchos::reduceAll(*graph->GetComm(), Teuchos::REDUCE_SUM, localRemote, Teuchos::outArg(globalRemote));
      out << "nodes in remote aggregates: " << globalRemote << std::endl;
      if (graph->GetComm()->getSize() > 1)
        TEST_EQUALITY(globalRemote > 0, true);
    }
}  // LeftoverPhases

// The tentative prolongator built from coupled MIS aggregates must interpolate the nullspace exactly.
TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, TentativeP, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  using TST            = Teuchos::ScalarTraits<SC>;
  using magnitude_type = typename TST::magnitudeType;
  using TMT            = Teuchos::ScalarTraits<magnitude_type>;

  Level fineLevel, coarseLevel;
  TestHelpers::TestFactory<SC, LO, GO, NO>::createTwoLevelHierarchy(fineLevel, coarseLevel);
  fineLevel.SetFactoryManager(Teuchos::null);
  coarseLevel.SetFactoryManager(Teuchos::null);

  RCP<Matrix> A = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DPoisson(30, 30);
  fineLevel.Request("A");
  fineLevel.Set("A", A);

  const LO NSdim             = 2;
  RCP<MultiVector> nullSpace = MultiVectorFactory::Build(A->getRowMap(), NSdim);
  nullSpace->randomize();
  fineLevel.Set("Nullspace", nullSpace);

  RCP<AmalgamationFactory> amalgFact = rcp(new AmalgamationFactory());
  RCP<CoalesceDropFactory> dropFact  = rcp(new CoalesceDropFactory());
  dropFact->SetFactory("UnAmalgamationInfo", amalgFact);
  RCP<MISAggregationFactory> aggFact = rcp(new MISAggregationFactory());
  aggFact->SetFactory("Graph", dropFact);
  aggFact->SetFactory("DofsPerNode", dropFact);

  RCP<CoarseMapFactory> coarseMapFact = rcp(new CoarseMapFactory());
  coarseMapFact->SetFactory("Aggregates", aggFact);
  RCP<TentativePFactory> TentativePFact = rcp(new TentativePFactory());
  TentativePFact->SetFactory("Aggregates", aggFact);
  TentativePFact->SetFactory("UnAmalgamationInfo", amalgFact);
  TentativePFact->SetFactory("CoarseMap", coarseMapFact);

  coarseLevel.Request("P", TentativePFact.get());
  coarseLevel.Request("Nullspace", TentativePFact.get());
  coarseLevel.Request(*TentativePFact);
  TentativePFact->Build(fineLevel, coarseLevel);

  RCP<Matrix> Ptent;
  coarseLevel.Get("P", Ptent, TentativePFact.get());
  RCP<MultiVector> coarseNullSpace = coarseLevel.Get<RCP<MultiVector>>("Nullspace", TentativePFact.get());

  TEST_EQUALITY(Ptent->getRowMap()->isSameAs(*A->getRowMap()), true);

  RCP<MultiVector> PtN = MultiVectorFactory::Build(Ptent->getRangeMap(), NSdim);
  Ptent->apply(*coarseNullSpace, *PtN, Teuchos::NO_TRANS, TST::one(), TST::zero());

  RCP<MultiVector> diff = MultiVectorFactory::Build(A->getRowMap(), NSdim);
  diff->update(TST::one(), *nullSpace, -TST::one(), *PtN, TST::zero());

  Teuchos::Array<magnitude_type> norms(NSdim);
  diff->norm2(norms);
  for (LO i = 0; i < NSdim; ++i) {
    out << "||NS_" << i << " - P*NS_c_" << i << " ||=" << norms[i] << std::endl;
    TEST_EQUALITY(norms[i] < 100 * TMT::eps(), true);
  }

  // Ptent^T Ptent = I (columns are orthonormal)
  RCP<MultiVector> ones  = MultiVectorFactory::Build(Ptent->getDomainMap(), 1);
  RCP<MultiVector> Pones = MultiVectorFactory::Build(Ptent->getRangeMap(), 1);
  RCP<MultiVector> PTP   = MultiVectorFactory::Build(Ptent->getDomainMap(), 1);
  ones->putScalar(TST::one());
  Ptent->apply(*ones, *Pones, Teuchos::NO_TRANS);
  Ptent->apply(*Pones, *PTP, Teuchos::TRANS);
  PTP->update(-TST::one(), *ones, TST::one());
  // Since columns of the same aggregate are orthogonal, P^T P 1 = 1.
  TEST_EQUALITY(PTP->getVector(0)->normInf() < 1000 * TMT::eps(), true);
}  // TentativeP

// Full hierarchy built with the ParameterListInterpreter.
TEUCHOS_UNIT_TEST_TEMPLATE_4_DECL(MISAggregationFactory, Hierarchy, Scalar, LocalOrdinal, GlobalOrdinal, Node) {
#include <MueLu_UseShortNames.hpp>
  MUELU_TESTING_SET_OSTREAM;
  MUELU_TESTING_LIMIT_SCOPE(Scalar, GlobalOrdinal, Node);

  using TST            = Teuchos::ScalarTraits<SC>;
  using magnitude_type = typename TST::magnitudeType;

  RCP<Matrix> A = TestHelpers::TestFactory<SC, LO, GO, NO>::Build2DPoisson(60, 60);

  for (std::string rankPriority : {"hash", "ml"}) {
    out << "aggregation: mis rank priority = " << rankPriority << std::endl;
    Teuchos::ParameterList paramList;
    paramList.set("verbosity", "high");
    paramList.set("aggregation: type", "mis");
    paramList.set("aggregation: mis rank priority", rankPriority);
    paramList.set("coarse: max size", 50);
    paramList.set("max levels", 4);
    paramList.set("smoother: type", "RELAXATION");
    paramList.sublist("smoother: params").set("relaxation: type", "Symmetric Gauss-Seidel");
    RCP<HierarchyManager> mueLuFactory = rcp(new ParameterListInterpreter(paramList));

    RCP<Hierarchy> H = mueLuFactory->CreateHierarchy();
    H->GetLevel(0)->Set("A", A);
    mueLuFactory->SetupHierarchy(*H);
    TEST_EQUALITY(H->GetNumLevels() > 2, true);

    RCP<MultiVector> X   = MultiVectorFactory::Build(A->getRowMap(), 1);
    RCP<MultiVector> RHS = MultiVectorFactory::Build(A->getRowMap(), 1);
    RCP<MultiVector> res = MultiVectorFactory::Build(A->getRowMap(), 1);
    X->randomize();
    A->apply(*X, *RHS);
    X->putScalar(TST::zero());

    Teuchos::Array<magnitude_type> norms0(1), norms(1);
    RHS->norm2(norms0);
    H->IsPreconditioner(false);
    H->Iterate(*RHS, *X, 30);
    A->apply(*X, *res);
    res->update(TST::one(), *RHS, -TST::one());
    res->norm2(norms);
    out << "relative residual after 30 V-cycles: " << norms[0] / norms0[0] << std::endl;
    TEST_EQUALITY(norms[0] / norms0[0] < 1e-6, true);
  }
}  // Hierarchy

#define MUELU_ETI_GROUP(Scalar, LO, GO, Node)                                                           \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Constructor, Scalar, LO, GO, Node)        \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Phase1RootsAreMIS2, Scalar, LO, GO, Node) \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Build1D, Scalar, LO, GO, Node)            \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Build2D, Scalar, LO, GO, Node)            \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Build2DElasticity, Scalar, LO, GO, Node)  \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, LeftoverPhases, Scalar, LO, GO, Node)     \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, TentativeP, Scalar, LO, GO, Node)         \
  TEUCHOS_UNIT_TEST_TEMPLATE_4_INSTANT(MISAggregationFactory, Hierarchy, Scalar, LO, GO, Node)

#include <MueLu_ETI_4arg.hpp>

}  // namespace MueLuTests
