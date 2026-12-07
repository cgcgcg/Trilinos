// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2AALGORITHM_DECL_HPP_
#define MUELU_MISAGGREGATIONPHASE2AALGORITHM_DECL_HPP_

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_AggregationAlgorithmBase.hpp"
#include "MueLu_MISAggregationPhase2aAlgorithm_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

namespace MueLu {
/*!
  @class MISAggregationPhase2aAlgorithm class.
  @brief Build new on-rank aggregates from leftover nodes with many unaggregated neighbors.
  @ingroup Aggregation

  ### Idea ###
  Step 1 of ML's ML_Aggregate_Phase2_3_Cleanup. A READY node with more than 3 graph entries forms a
  new aggregate with its READY on-rank neighbors, if the fraction of such neighbors exceeds
  (fraction of aggregated nodes)^"aggregation: phase2a agg factor". The aggregates are rank local.

  ### Comments ###
  Only nodes with state READY are changed to AGGREGATED.
  This phase requires communication and must be called on all ranks.
*/

template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationPhase2aAlgorithm : public MueLu::AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node> {
#undef MUELU_MISAGGREGATIONPHASE2AALGORITHM_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. If no communication helper is given, it is built from the graph.
  MISAggregationPhase2aAlgorithm(const RCP<const MISAggregationCommHelper>& commHelper = Teuchos::null)
    : commHelper_(commHelper) {}

  //! Destructor.
  virtual ~MISAggregationPhase2aAlgorithm() {}

  //@}

  //! @name Aggregation methods.
  //@{

  /*! @brief Coupled aggregation. */
  void BuildAggregatesNonKokkos(const ParameterList& params, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat, LO& numNonAggregatedNodes) const;

  //! Not implemented, throws.
  void BuildAggregates(const ParameterList& params,
                       const LWGraph_kokkos& graph,
                       Aggregates& aggregates,
                       typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& aggStat,
                       LO& numNonAggregatedNodes) const;
  //@}

  std::string description() const { return "MIS Phase 2a (new local aggregates)"; }

 private:
  RCP<const MISAggregationCommHelper> commHelper_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONPHASE2AALGORITHM_SHORT

#endif /* MUELU_MISAGGREGATIONPHASE2AALGORITHM_DECL_HPP_ */
