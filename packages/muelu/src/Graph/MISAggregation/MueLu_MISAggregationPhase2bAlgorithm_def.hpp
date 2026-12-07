// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2BALGORITHM_DEF_HPP_
#define MUELU_MISAGGREGATIONPHASE2BALGORITHM_DEF_HPP_

#include <limits>
#include <vector>

#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationPhase2bAlgorithm_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2bAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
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

  const LO numLocalAggregates = aggregates.GetNumAggregates();

  const LO initialWeight = 100;
  const LO weightPenalty = 10;
  std::vector<LO> connectWeight(numRows, initialWeight);
  std::vector<LO> aggIncremented(numLocalAggregates, 0);
  std::vector<LO> numConnections(numLocalAggregates, 0);

  // neighbor in an aggregate owned by this rank
  auto inLocalAggregate = [&](LO neigh) {
    return graph.isLocalNeighborVertex(neigh) && procWinner[neigh] == myRank;
  };

  for (int sweep = 0; sweep < 2; sweep++) {
    for (LO i = 0; i < numRows; i++) {
      if (aggStat[i] != READY)
        continue;

      auto neighbors = graph.getNeighborVertices(i);
      for (int j = 0; j < neighbors.length; j++) {
        LO neigh = neighbors(j);
        if (neigh != i && inLocalAggregate(neigh))
          numConnections[vertex2AggId[neigh]] += connectWeight[neigh];
      }

      LO bestScore   = std::numeric_limits<LO>::lowest();
      LO bestAgg     = -1;
      LO bestConnect = -1;
      for (int j = 0; j < neighbors.length; j++) {
        LO neigh = neighbors(j);
        if (neigh == i || !inLocalAggregate(neigh))
          continue;
        LO agg   = vertex2AggId[neigh];
        LO score = numConnections[agg] - aggIncremented[agg];
        if (score > bestScore) {
          bestAgg     = agg;
          bestScore   = score;
          bestConnect = connectWeight[neigh];
        } else if (bestAgg == agg && connectWeight[neigh] > bestConnect)
          bestConnect = connectWeight[neigh];
      }

      // reset counters only after all neighbors have been scored
      for (int j = 0; j < neighbors.length; j++) {
        LO neigh = neighbors(j);
        if (neigh != i && inLocalAggregate(neigh))
          numConnections[vertex2AggId[neigh]] = 0;
      }

      if (bestAgg >= 0 && bestScore >= 0) {
        aggStat[i]      = AGGREGATED;
        vertex2AggId[i] = bestAgg;
        procWinner[i]   = myRank;
        aggIncremented[bestAgg]++;
        connectWeight[i] = bestConnect - weightPenalty;
        numNonAggregatedNodes--;
      }
    }
  }

  helper->UpdateAggregateGhosts(aggregates);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2bAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregates(const ParameterList& /* params */,
                    const LWGraph_kokkos& /* graph */,
                    Aggregates& /* aggregates */,
                    typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& /* aggStat */,
                    LO& /* numNonAggregatedNodes */) const {
  throw Exceptions::RuntimeError("MISAggregationPhase2bAlgorithm: only the host version (LWGraph) is implemented.");
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONPHASE2BALGORITHM_DEF_HPP_ */
