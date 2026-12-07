// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE3ALGORITHM_DEF_HPP_
#define MUELU_MISAGGREGATIONPHASE3ALGORITHM_DEF_HPP_

#include <vector>

#include <Teuchos_Comm.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationPhase3Algorithm_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase3Algorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregatesNonKokkos(const ParameterList& /* params */, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat,
                             LO& numNonAggregatedNodes) const {
  Monitor m(*this, "BuildAggregatesNonKokkos");

  RCP<const MISAggregationCommHelper> helper = commHelper_;
  if (helper.is_null())
    helper = rcp(new MISAggregationCommHelper(graph));

  const LO numRows = graph.GetNodeNumVertices();
  const int myRank = graph.GetComm()->getRank();

  ArrayRCP<LO> vertex2AggId = aggregates.GetVertex2AggId()->getDataNonConst(0);
  ArrayRCP<LO> procWinner   = aggregates.GetProcWinner()->getDataNonConst(0);

  LO numLocalAggregates = aggregates.GetNumAggregates();
  GO numLocalSingletons = 0;

  std::vector<LO> aggList;
  for (LO i = 0; i < numRows; i++) {
    if (aggStat[i] != READY)
      continue;

    auto neighbors = graph.getNeighborVertices(i);

    // Try to build a new aggregate with all unaggregated on-rank neighbors.
    aggList.assign(1, i);
    for (int j = 0; j < neighbors.length; j++) {
      LO neigh = neighbors(j);
      if (neigh != i && graph.isLocalNeighborVertex(neigh) && aggStat[neigh] == READY)
        aggList.push_back(neigh);
    }
    if (aggList.size() > 1) {
      LO aggIndex = numLocalAggregates++;
      aggregates.SetIsRoot(i);
      for (LO k : aggList) {
        aggStat[k]      = AGGREGATED;
        vertex2AggId[k] = aggIndex;
        procWinner[k]   = myRank;
      }
      numNonAggregatedNodes -= aggList.size();
      continue;
    }

    // Otherwise join an adjacent aggregate: prefer one owned by this rank.
    LO joinNeighbor = -1;
    for (int j = 0; j < neighbors.length && joinNeighbor < 0; j++) {
      LO neigh = neighbors(j);
      if (neigh != i && procWinner[neigh] == myRank)
        joinNeighbor = neigh;
    }
    for (int j = 0; j < neighbors.length && joinNeighbor < 0; j++) {
      LO neigh = neighbors(j);
      if (neigh != i && procWinner[neigh] != MUELU_UNASSIGNED && helper->IsGhostedOn(i, procWinner[neigh]))
        joinNeighbor = neigh;
    }

    if (joinNeighbor >= 0) {
      vertex2AggId[i] = vertex2AggId[joinNeighbor];
      procWinner[i]   = procWinner[joinNeighbor];
    } else {
      // singleton
      aggregates.SetIsRoot(i);
      vertex2AggId[i] = numLocalAggregates++;
      procWinner[i]   = myRank;
      numLocalSingletons++;
    }
    aggStat[i] = AGGREGATED;
    numNonAggregatedNodes--;
  }
  aggregates.SetNumAggregates(numLocalAggregates);

  helper->UpdateAggregateGhosts(aggregates);

  if (this->IsPrint(Statistics1)) {
    GO numGlobalSingletons = 0;
    Teuchos::reduceAll(*graph.GetComm(), Teuchos::REDUCE_SUM, numLocalSingletons, Teuchos::outArg(numGlobalSingletons));
    this->GetOStream(Statistics1) << "  WARNING Rank " << myRank << " singletons :" << numLocalSingletons << " (phase), " << numGlobalSingletons << " (global)" << std::endl;
  }
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase3Algorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregates(const ParameterList& /* params */,
                    const LWGraph_kokkos& /* graph */,
                    Aggregates& /* aggregates */,
                    typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& /* aggStat */,
                    LO& /* numNonAggregatedNodes */) const {
  throw Exceptions::RuntimeError("MISAggregationPhase3Algorithm: only the host version (LWGraph) is implemented.");
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONPHASE3ALGORITHM_DEF_HPP_ */
