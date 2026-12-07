// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2BALGORITHM_DECL_HPP_
#define MUELU_MISAGGREGATIONPHASE2BALGORITHM_DECL_HPP_

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_AggregationAlgorithmBase.hpp"
#include "MueLu_MISAggregationPhase2bAlgorithm_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

namespace MueLu {
/*!
  @class MISAggregationPhase2bAlgorithm class.
  @brief Add leftover nodes to adjacent aggregates owned by this rank.
  @ingroup Aggregation

  ### Idea ###
  Step 2 of ML's ML_Aggregate_Phase2_3_Cleanup. Every READY node joins the adjacent on-rank aggregate
  with the best score. The score of an aggregate is the sum of the connection weights of the node's
  neighbors in that aggregate minus the number of nodes the aggregate already received in this phase.
  Nodes aggregated in earlier phases have weight 100, nodes added in this phase have the weight of
  their best connection minus 10. Two sweeps are performed.
  (ML resets the connection counter of an aggregate while still scoring the remaining neighbors;
  here the counters are reset after scoring.)

  ### Comments ###
  Only nodes with state READY are changed to AGGREGATED.
  This phase requires communication and must be called on all ranks.
*/

template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationPhase2bAlgorithm : public MueLu::AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node> {
#undef MUELU_MISAGGREGATIONPHASE2BALGORITHM_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. If no communication helper is given, it is built from the graph.
  MISAggregationPhase2bAlgorithm(const RCP<const MISAggregationCommHelper>& commHelper = Teuchos::null)
    : commHelper_(commHelper) {}

  //! Destructor.
  virtual ~MISAggregationPhase2bAlgorithm() {}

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

  std::string description() const { return "MIS Phase 2b (expansion of local aggregates)"; }

 private:
  RCP<const MISAggregationCommHelper> commHelper_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONPHASE2BALGORITHM_SHORT

#endif /* MUELU_MISAGGREGATIONPHASE2BALGORITHM_DECL_HPP_ */
