// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONFACTORY_DEF_HPP_
#define MUELU_MISAGGREGATIONFACTORY_DEF_HPP_

#include <climits>
#include <iomanip>
#include <sstream>

#include <Xpetra_Map.hpp>
#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationFactory_decl.hpp"

#include "MueLu_OnePtAggregationAlgorithm.hpp"
#include "MueLu_PreserveDirichletAggregationAlgorithm.hpp"

#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_MISAggregationPhase1Algorithm.hpp"
#include "MueLu_MISAggregationPhase2aAlgorithm.hpp"
#include "MueLu_MISAggregationPhase2bAlgorithm.hpp"
#include "MueLu_MISAggregationPhase2cAlgorithm.hpp"
#include "MueLu_MISAggregationPhase3Algorithm.hpp"

#include "MueLu_Level.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_LWGraph_kokkos.hpp"
#include "MueLu_Aggregates.hpp"
#include "MueLu_MasterList.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
MISAggregationFactory<LocalOrdinal, GlobalOrdinal, Node>::MISAggregationFactory() {}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
MISAggregationFactory<LocalOrdinal, GlobalOrdinal, Node>::~MISAggregationFactory() = default;

template <class LocalOrdinal, class GlobalOrdinal, class Node>
RCP<const ParameterList> MISAggregationFactory<LocalOrdinal, GlobalOrdinal, Node>::GetValidParameterList() const {
  RCP<ParameterList> validParamList = rcp(new ParameterList());

#define SET_VALID_ENTRY(name) validParamList->setEntry(name, MasterList::getEntry(name))
  SET_VALID_ENTRY("aggregation: enable phase 1");
  SET_VALID_ENTRY("aggregation: enable phase 2a");
  SET_VALID_ENTRY("aggregation: enable phase 2b");
  SET_VALID_ENTRY("aggregation: enable phase 3");
  SET_VALID_ENTRY("aggregation: phase2a agg factor");
  SET_VALID_ENTRY("aggregation: preserve Dirichlet points");
  SET_VALID_ENTRY("aggregation: allow user-specified singletons");
  SET_VALID_ENTRY("aggregation: mis remote leftovers");
  SET_VALID_ENTRY("aggregation: mis rank priority");
  validParamList->getEntry("aggregation: mis rank priority").setValidator(rcp(new Teuchos::StringValidator(Teuchos::tuple<std::string>("hash", "ml"))));
#undef SET_VALID_ENTRY

  // general variables needed in AggregationFactory
  validParamList->set<RCP<const FactoryBase>>("Graph", null, "Generating factory of the graph");
  validParamList->set<RCP<const FactoryBase>>("DofsPerNode", null, "Generating factory for variable \'DofsPerNode\', usually the same as for \'Graph\'");

  // special variables necessary for OnePtAggregationAlgorithm
  validParamList->set<std::string>("OnePt aggregate map name", "", "Name of input map for single node aggregates. (default='')");
  validParamList->set<std::string>("OnePt aggregate map factory", "", "Generating factory of (DOF) map for single node aggregates.");

  return validParamList;
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationFactory<LocalOrdinal, GlobalOrdinal, Node>::DeclareInput(Level& currentLevel) const {
  Input(currentLevel, "Graph");
  Input(currentLevel, "DofsPerNode");

  const ParameterList& pL = GetParameterList();

  // request special data necessary for OnePtAggregationAlgorithm
  std::string mapOnePtName = pL.get<std::string>("OnePt aggregate map name");
  if (mapOnePtName.length() > 0) {
    std::string mapOnePtFactName = pL.get<std::string>("OnePt aggregate map factory");
    if (mapOnePtFactName == "" || mapOnePtFactName == "NoFactory") {
      currentLevel.DeclareInput(mapOnePtName, NoFactory::get());
    } else {
      RCP<const FactoryBase> mapOnePtFact = GetFactory(mapOnePtFactName);
      currentLevel.DeclareInput(mapOnePtName, mapOnePtFact.get());
    }
  }
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationFactory<LocalOrdinal, GlobalOrdinal, Node>::Build(Level& currentLevel) const {
  FactoryMonitor m(*this, "Build", currentLevel);

  ParameterList pL = GetParameterList();

  // "Graph" can have type "LWGraph" or "LWGraph_kokkos". The MIS phases only run on host.
  RCP<const LWGraph> graph;
  if (IsType<RCP<LWGraph>>(currentLevel, "Graph")) {
    graph = Get<RCP<LWGraph>>(currentLevel, "Graph");
  } else if (IsType<RCP<LWGraph_kokkos>>(currentLevel, "Graph")) {
    RCP<LWGraph_kokkos> graph_kokkos = Get<RCP<LWGraph_kokkos>>(currentLevel, "Graph");
    graph                            = graph_kokkos->copyToHost();
  } else {
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::invalid_argument, "Graph has bad type.");
  }

  RCP<Aggregates> aggregates                     = rcp(new Aggregates(*graph));
  RCP<const Teuchos::Comm<int>> comm             = graph->GetComm();
  const LO numRows                               = graph->GetNodeNumVertices();
  const int myRank                               = comm->getRank();
  RCP<const MISAggregationCommHelper> commHelper = rcp(new MISAggregationCommHelper(*graph));

  // define aggregation algorithms
  RCP<const FactoryBase> graphFact = GetFactory("Graph");

  algos_.clear();
  algos_.push_back(rcp(new PreserveDirichletAggregationAlgorithm(graphFact)));
  if (pL.get<bool>("aggregation: allow user-specified singletons") == true) algos_.push_back(rcp(new OnePtAggregationAlgorithm(graphFact)));
  if (pL.get<bool>("aggregation: enable phase 1") == true) algos_.push_back(rcp(new MISAggregationPhase1Algorithm(commHelper)));
  if (pL.get<bool>("aggregation: enable phase 2a") == true) algos_.push_back(rcp(new MISAggregationPhase2aAlgorithm(commHelper)));
  if (pL.get<bool>("aggregation: enable phase 2b") == true) algos_.push_back(rcp(new MISAggregationPhase2bAlgorithm(commHelper)));
  if (pL.get<bool>("aggregation: mis remote leftovers") == true) algos_.push_back(rcp(new MISAggregationPhase2cAlgorithm(commHelper)));
  if (pL.get<bool>("aggregation: enable phase 3") == true) algos_.push_back(rcp(new MISAggregationPhase3Algorithm(commHelper)));

  std::string mapOnePtName = pL.get<std::string>("OnePt aggregate map name");
  RCP<Map> OnePtMap        = Teuchos::null;
  if (mapOnePtName.length()) {
    std::string mapOnePtFactName = pL.get<std::string>("OnePt aggregate map factory");
    if (mapOnePtFactName == "" || mapOnePtFactName == "NoFactory") {
      OnePtMap = currentLevel.Get<RCP<Map>>(mapOnePtName, NoFactory::get());
    } else {
      RCP<const FactoryBase> mapOnePtFact = GetFactory(mapOnePtFactName);
      OnePtMap                            = currentLevel.Get<RCP<Map>>(mapOnePtName, mapOnePtFact.get());
    }
  }

  // Build
  aggregates->setObjectLabel("MIS");

  // construct aggStat information
  using AggStatHostType = typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType;
  AggStatHostType aggStat(Kokkos::ViewAllocateWithoutInitializing("aggregation status"), numRows);
  Kokkos::deep_copy(aggStat, READY);

  // Dirichlet nodes
  {
    auto dirichletBoundaryMap = graph->GetBoundaryNodeMap();
    for (LO i = 0; i < numRows; i++)
      if (dirichletBoundaryMap(i) == true)
        aggStat(i) = BOUNDARY;
  }

  if (OnePtMap != Teuchos::null) {
    LO nDofsPerNode = Get<LO>(currentLevel, "DofsPerNode");
    GO indexBase    = graph->GetDomainMap()->getIndexBase();
    for (LO i = 0; i < numRows; i++) {
      // reconstruct global row id (FIXME only works for contiguous maps)
      GO grid = (graph->GetDomainMap()->getGlobalElement(i) - indexBase) * nDofsPerNode + indexBase;

      for (LO kr = 0; kr < nDofsPerNode; kr++)
        if (OnePtMap->isNodeGlobalElement(grid + kr))
          aggStat(i) = ONEPT;
    }
  }

  LO numNonAggregatedNodes = numRows;

  std::vector<GO> localStats;
  if (IsPrint(Statistics1)) {
    localStats    = std::vector<GO>(1 + 2 * algos_.size());
    localStats[0] = numRows;
  }
  for (size_t a = 0; a < algos_.size(); a++) {
    std::string phase = algos_[a]->description();

    SubFactoryMonitor sfm2(*this, "Algo \"" + phase + "\"", currentLevel);
    int oldRank = algos_[a]->SetProcRankVerbose(this->GetProcRankVerbose());

    // The MIS phases communicate, so they are called on every rank even if no local nodes are left.
    algos_[a]->BuildAggregatesNonKokkos(pL, *graph, *aggregates, aggStat, numNonAggregatedNodes);
    algos_[a]->SetProcRankVerbose(oldRank);

    if (IsPrint(Statistics1)) {
      localStats[2 * a + 1] = numRows - numNonAggregatedNodes;  // num local aggregated nodes
      localStats[2 * a + 2] = aggregates->GetNumAggregates();   // num local aggregates
    }
  }
  if (IsPrint(Statistics1)) {
    std::vector<GO> globalStats(1 + 2 * algos_.size());
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, (int)localStats.size(), localStats.data(), globalStats.data());
    GO numGlobalRows           = globalStats[0];
    GO numGlobalAggregatedPrev = 0, numGlobalAggsPrev = 0;
    std::stringstream ss;
    for (size_t a = 0; a < algos_.size(); a++) {
      std::string phase              = algos_[a]->description();
      GO numGlobalAggregated         = globalStats[2 * a + 1];
      GO numGlobalAggs               = globalStats[2 * a + 2];
      GO numGlobalNonAggregatedNodes = numGlobalRows - numGlobalAggregatedPrev;
      double aggPercent              = 100 * as<double>(numGlobalAggregated) / as<double>(numGlobalRows);
      if (aggPercent > 99.99 && aggPercent < 100.00) {
        // Due to round off we could get 100.00% display even if there are some remaining nodes.
        aggPercent = 99.99;
      }

      ss << "Algo \"" + phase + "\"" + (numGlobalNonAggregatedNodes == 0 ? " [no nodes left to aggregate]" : "") << std::endl
         << "  aggregated : " << (numGlobalAggregated - numGlobalAggregatedPrev) << " (phase), " << std::fixed
         << std::setprecision(2) << numGlobalAggregated << "/" << numGlobalRows << " [" << aggPercent << "%] (total)\n"
         << "  remaining  : " << numGlobalRows - numGlobalAggregated << "\n"
         << "  aggregates : " << numGlobalAggs - numGlobalAggsPrev << " (phase), " << numGlobalAggs << " (total)" << std::endl;
      numGlobalAggregatedPrev = numGlobalAggregated;
      numGlobalAggsPrev       = numGlobalAggs;
    }
    GetOStream(Statistics1) << ss.str();
  }

  TEUCHOS_TEST_FOR_EXCEPTION(numNonAggregatedNodes, Exceptions::RuntimeError, "MueLu::MISAggregationFactory::Build: Leftover nodes found! Error!");

  // Aggregates cross processors if any owned node belongs to an aggregate owned by another rank.
  {
    ArrayRCP<const LO> procWinner = aggregates->GetProcWinner()->getData(0);
    int localCross = 0, globalCross = 0;
    for (LO i = 0; i < numRows; i++)
      if (procWinner[i] != MUELU_UNASSIGNED && procWinner[i] != myRank) {
        localCross = 1;
        break;
      }
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, localCross, Teuchos::outArg(globalCross));
    aggregates->AggregatesCrossProcessors(globalCross != 0);
    GetOStream(Statistics1) << "  aggregates cross processors: " << (globalCross != 0 ? "yes" : "no") << std::endl;
  }
  aggregates->ComputeAggregateSizes(true /*forceRecompute*/);

  Set(currentLevel, "Aggregates", aggregates);
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONFACTORY_DEF_HPP_ */
