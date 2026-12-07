// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2AALGORITHM_DEF_HPP_
#define MUELU_MISAGGREGATIONPHASE2AALGORITHM_DEF_HPP_

#include <cmath>
#include <vector>

#include <Teuchos_Comm.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationPhase2aAlgorithm_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2aAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregatesNonKokkos(const ParameterList& params, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat,
                             LO& numNonAggregatedNodes) const {
  Monitor m(*this, "BuildAggregatesNonKokkos");

  RCP<const MISAggregationCommHelper> helper = commHelper_;
  if (helper.is_null())
    helper = rcp(new MISAggregationCommHelper(graph));

  const double aggFactor = params.get<double>("aggregation: phase2a agg factor");

  const LO numRows = graph.GetNodeNumVertices();
  const int myRank = graph.GetComm()->getRank();

  ArrayRCP<LO> vertex2AggId = aggregates.GetVertex2AggId()->getDataNonConst(0);
  ArrayRCP<LO> procWinner   = aggregates.GetProcWinner()->getDataNonConst(0);

  // Fraction of aggregated non-Dirichlet nodes
  auto boundaryNodes = graph.GetBoundaryNodeMap();
  GO localCounts[3]  = {0, 0, Teuchos::as<GO>(numRows)}, globalCounts[3];
  for (LO i = 0; i < numRows; i++) {
    if (boundaryNodes(i))
      localCounts[1]++;
    else if (procWinner[i] != MUELU_UNASSIGNED)
      localCounts[0]++;
  }
  Teuchos::reduceAll(*graph.GetComm(), Teuchos::REDUCE_SUM, 3, localCounts, globalCounts);
  const double factor = std::pow(Teuchos::as<double>(globalCounts[0]) / Teuchos::as<double>(globalCounts[2] - globalCounts[1] + 1), aggFactor);

  LO numLocalAggregates = aggregates.GetNumAggregates();
  std::vector<LO> aggList;
  for (LO i = 0; i < numRows; i++) {
    if (aggStat[i] != READY)
      continue;

    aggList.assign(1, i);
    LO rowLength   = 1;
    auto neighbors = graph.getNeighborVertices(i);
    for (int j = 0; j < neighbors.length; j++) {
      LO neigh = neighbors(j);
      if (neigh == i)
        continue;
      rowLength++;
      if (graph.isLocalNeighborVertex(neigh) && aggStat[neigh] == READY)
        aggList.push_back(neigh);
    }

    if (rowLength > 3 && Teuchos::as<double>(aggList.size()) / Teuchos::as<double>(rowLength) > factor) {
      LO aggIndex = numLocalAggregates++;
      aggregates.SetIsRoot(i);
      for (LO k : aggList) {
        aggStat[k]      = AGGREGATED;
        vertex2AggId[k] = aggIndex;
        procWinner[k]   = myRank;
      }
      numNonAggregatedNodes -= aggList.size();
    }
  }
  aggregates.SetNumAggregates(numLocalAggregates);

  helper->UpdateAggregateGhosts(aggregates);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2aAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregates(const ParameterList& /* params */,
                    const LWGraph_kokkos& /* graph */,
                    Aggregates& /* aggregates */,
                    typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& /* aggStat */,
                    LO& /* numNonAggregatedNodes */) const {
  throw Exceptions::RuntimeError("MISAggregationPhase2aAlgorithm: only the host version (LWGraph) is implemented.");
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONPHASE2AALGORITHM_DEF_HPP_ */
