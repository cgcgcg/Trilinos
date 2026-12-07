// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2CALGORITHM_DECL_HPP_
#define MUELU_MISAGGREGATIONPHASE2CALGORITHM_DECL_HPP_

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_AggregationAlgorithmBase.hpp"
#include "MueLu_MISAggregationPhase2cAlgorithm_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

namespace MueLu {
/*!
  @class MISAggregationPhase2cAlgorithm class.
  @brief Add leftover nodes to adjacent aggregates owned by other ranks.
  @ingroup Aggregation

  ### Idea ###
  Step 3 of ML's ML_Aggregate_Phase2_3_Cleanup. A READY node joins an adjacent aggregate which is
  owned by another rank, provided that rank has the node in its overlapping map (so that it can build
  the corresponding row of the tentative prolongator). Among the candidate aggregates, the one with
  the most connections to the node is chosen.

  ### Comments ###
  Only nodes with state READY are changed to AGGREGATED.
  This phase requires communication and must be called on all ranks.
*/

template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationPhase2cAlgorithm : public MueLu::AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node> {
#undef MUELU_MISAGGREGATIONPHASE2CALGORITHM_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. If no communication helper is given, it is built from the graph.
  MISAggregationPhase2cAlgorithm(const RCP<const MISAggregationCommHelper>& commHelper = Teuchos::null)
    : commHelper_(commHelper) {}

  //! Destructor.
  virtual ~MISAggregationPhase2cAlgorithm() {}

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

  std::string description() const { return "MIS Phase 2c (expansion into remote aggregates)"; }

 private:
  RCP<const MISAggregationCommHelper> commHelper_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONPHASE2CALGORITHM_SHORT

#endif /* MUELU_MISAGGREGATIONPHASE2CALGORITHM_DECL_HPP_ */
